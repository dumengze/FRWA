import json
from pathlib import Path

from src.integrations.nerfstudio import NerfstudioAdapter


def test_input_type_selects_video_for_video_file(tmp_path: Path):
    video = tmp_path / "capture.mp4"
    video.write_bytes(b"x" * 2048)
    kind, path = NerfstudioAdapter.resolve_input(str(video))
    assert kind == "video"
    assert path == video


def test_input_type_selects_images_for_image_directory(tmp_path: Path):
    (tmp_path / "001.jpg").write_bytes(b"x")
    kind, path = NerfstudioAdapter.resolve_input(str(tmp_path))
    assert kind == "images"
    assert path == tmp_path


def test_pose_count_reads_transforms_artifact(tmp_path: Path):
    (tmp_path / "transforms.json").write_text(
        json.dumps({"frames": [{"file_path": "a"}, {"file_path": "b"}]}),
        encoding="utf-8",
    )
    count, path = NerfstudioAdapter.transforms_frame_count(tmp_path)
    assert count == 2
    assert path.endswith("transforms.json")


def test_ply_verification_reads_header(tmp_path: Path):
    ply = tmp_path / "point_cloud.ply"
    ply.write_bytes(
        b"ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n1 1 1\n"
        + b" " * 128
    )
    detail = NerfstudioAdapter.inspect_ply(ply)
    assert detail["valid"]
    assert detail["vertex_count"] == 2

from src.integrations.command import CommandRunner


def test_extract_viewer_url_prefers_localhost():
    url = NerfstudioAdapter.extract_viewer_url(
        "done\nOpen the viewer at http://example.com/viewer\nAlso try http://127.0.0.1:7007/\n"
    )
    assert url.startswith("http://127.0.0.1:7007")


def test_process_data_uses_manual_images_tool_call_by_default(tmp_path: Path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"x" * 2048)
    out = tmp_path / "input"
    runner = CommandRunner(tmp_path / "run", dry_run=True)
    adapter = NerfstudioAdapter(runner)

    receipt = adapter.process_data(
        {
            "conda_env": "nerfstudio311",
            "nerfstudio_workdir": str(tmp_path),
            "nerfstudio_input_path": str(video),
            "nerfstudio_output_dir": str(out),
            "nerfstudio_process_kind": "images",
        },
        timeout_s=60,
    )

    assert receipt.ok
    argv = [str(part) for part in receipt.evidence["argv"]]
    joined = " ".join(argv)
    assert "run" in argv or "run" in joined
    assert "-n" in argv or "-n" in joined
    assert "nerfstudio311" in joined
    assert "ns-process-data" in joined
    assert "activate" not in joined


def test_train_and_export_also_use_conda_run_subenv(tmp_path: Path):
    data = tmp_path / "processed"
    data.mkdir()
    (data / "transforms.json").write_text('{"frames":[{"file_path":"a"}]}', encoding="utf-8")
    export_dir = tmp_path / "export"
    runner = CommandRunner(tmp_path / "run", dry_run=True)
    adapter = NerfstudioAdapter(runner)
    params = {
        "conda_env": "nerfstudio311",
        "nerfstudio_workdir": str(tmp_path),
        "nerfstudio_output_dir": str(data),
        "nerfstudio_export_dir": str(export_dir),
        "nerfstudio_export_config_path": str(tmp_path / "config.yml"),
        "pointcloud_num_points": 1000,
    }
    (tmp_path / "config.yml").write_text("ok\n", encoding="utf-8")

    train = adapter.train(params, timeout_s=60)
    assert train.ok
    train_joined = " ".join(str(part) for part in train.evidence["argv"])
    assert "run" in train_joined and "nerfstudio311" in train_joined
    assert "ns-train" in train_joined
    assert "quit-on-train-completion" in train_joined
    assert "activate" not in train_joined

    export = adapter.export(params, timeout_s=60, config_path=str(tmp_path / "config.yml"))
    assert export.ok
    export_joined = " ".join(str(part) for part in export.evidence["argv"])
    assert "run" in export_joined and "nerfstudio311" in export_joined
    assert "ns-export" in export_joined


def test_assert_uses_conda_run_rejects_activate_or_bare_python():
    NerfstudioAdapter.assert_uses_conda_run(
        ["conda", "run", "--no-capture-output", "-n", "nerfstudio311", "--cwd", "D:/x", "ns-train"],
        "nerfstudio311",
    )
    try:
        NerfstudioAdapter.assert_uses_conda_run(
            ["cmd.exe", "/c", "cd /d x && call conda activate nerfstudio311 && ns-train"],
            "nerfstudio311",
        )
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "conda run" in str(exc) or "cmd.exe" in str(exc)
    try:
        NerfstudioAdapter.assert_uses_conda_run(["python", "-c", "import nerfstudio"], "nerfstudio311")
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "conda run" in str(exc)


def test_activated_terminal_argv_enters_workdir_and_activates_env(tmp_path: Path):
    workdir = tmp_path / "nerfstudio"
    workdir.mkdir()
    argv = NerfstudioAdapter.activated_terminal_argv(str(workdir), "nerfstudio311", ["ns-train", "nerfacto"])
    NerfstudioAdapter.assert_uses_conda_run(argv, "nerfstudio311")
    joined = " ".join(str(part) for part in argv)
    assert "ns-train" in joined
    assert "nerfstudio311" in joined
    assert "--cwd" in joined
    assert str(workdir.expanduser()) in joined
    assert "activate" not in joined


def test_resolve_workdir_promotes_nested_package_folder(tmp_path: Path):
    repo = tmp_path / "nerfstudio"
    package = repo / "nerfstudio"
    (repo / "data").mkdir(parents=True)
    (repo / "exports").mkdir()
    package.mkdir()
    resolved = NerfstudioAdapter.resolve_workdir({"nerfstudio_workdir": str(package)})
    assert resolved == repo
    resolved_root = NerfstudioAdapter.resolve_workdir({"nerfstudio_workdir": str(repo)})
    assert resolved_root == repo


def test_environment_check_reports_missing_workdir(tmp_path: Path):
    runner = CommandRunner(tmp_path / "run", dry_run=True)
    adapter = NerfstudioAdapter(runner)
    missing = tmp_path / "missing_workdir"
    receipt = adapter.check_environment(
        {"conda_env": "nerfstudio", "nerfstudio_workdir": str(missing)},
        timeout_s=30,
    )
    assert not receipt.ok
    assert "does not exist" in receipt.message


def test_environment_check_requires_data_folder(tmp_path: Path):
    runner = CommandRunner(tmp_path / "run", dry_run=True)
    adapter = NerfstudioAdapter(runner)
    empty = tmp_path / "empty_root"
    empty.mkdir()
    receipt = adapter.check_environment(
        {"conda_env": "nerfstudio", "nerfstudio_workdir": str(empty)},
        timeout_s=30,
    )
    assert not receipt.ok
    assert "data/" in receipt.message or "data" in receipt.message


def test_start_viewer_dry_run_uses_ns_viewer(tmp_path: Path):
    runner = CommandRunner(tmp_path / "run", dry_run=True)
    adapter = NerfstudioAdapter(runner)
    config = tmp_path / "config.yml"
    config.write_text("ok\n", encoding="utf-8")
    receipt = adapter.start_viewer(
        {
            "conda_env": "nerfstudio",
            "nerfstudio_workdir": str(tmp_path),
        },
        str(config),
        timeout_s=60,
    )
    assert receipt.ok
    assert receipt.evidence.get("viewer_url")
    joined = " ".join(str(part) for part in receipt.evidence["argv"])
    assert "ns-viewer" in joined
    assert "load-config" in joined
    import sys
    import time

    runner = CommandRunner(tmp_path / "run", dry_run=False)
    started = time.monotonic()
    result = runner.run(
        [
            sys.executable,
            "-u",
            "-c",
            "import sys; "
            "print('Viewer running locally at: http://localhost:7007', flush=True); "
            "print('Training Finished', flush=True); "
            "sys.stdout.flush(); "
            "import time; time.sleep(60)",
        ],
        cwd=None,
        timeout_s=30,
        label="train_nerfacto",
        success_when=("Training Finished",),
    )
    elapsed = time.monotonic() - started
    assert result.completed_by_success_signal, result
    assert result.ok
    assert elapsed < 15
    assert "Training Finished" in result.stdout
