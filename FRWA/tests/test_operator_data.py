from src.operator_data import (
    confirm_updates,
    gate_needed,
    initialize_operator_inputs,
    is_confirmed,
    is_ready,
    skip_param_for,
    validate_result_path,
)
from src.workflow_catalog import DEFAULT_PROFILE, get_profile_steps


def _write_ply(path) -> None:
    path.write_bytes(
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n"
    )


def test_settings_paths_are_prefills_until_confirmed(tmp_path):
    existing = tmp_path / "map.ply"
    _write_ply(existing)
    params = initialize_operator_inputs({"global_map_path": str(existing)})
    assert not is_confirmed(params, "global_map_path")
    assert not is_ready(params, "global_map_path")
    params.update(
        confirm_updates(params, "global_map_path", str(existing), skipped=True, step_key="stage1.prompt_mapping")
    )
    assert is_ready(params, "global_map_path")
    assert "stage1.prompt_mapping" in params["skipped_steps"]


def test_every_catalog_step_is_skippable_via_skip_param():
    steps = get_profile_steps(DEFAULT_PROFILE)
    assert all(step.skippable for step in steps)
    by_action = {step.action: step for step in steps}
    prompt_targets = {
        skip_param_for(step)
        for step in steps
        if step.action == "prompt_manual_stage"
    }
    wait_targets = {
        skip_param_for(step)
        for step in steps
        if step.action == "wait_for_manual_path"
    }
    assert prompt_targets == {
        "global_map_path",
        "nerfstudio_input_path",
        "segmented_ply_path",
    }
    assert wait_targets == {
        "global_map_path",
        "nerfstudio_input_path",
        "segmented_ply_path",
    }
    assert skip_param_for(by_action["process_nerfstudio_data"]) == "nerfstudio_output_dir"
    assert skip_param_for(by_action["train_nerfacto"]) == "nerfstudio_export_config_path"
    assert skip_param_for(by_action["export_pointcloud"]) == "ply_path"
    assert skip_param_for(by_action["verify_final_result"]) == "ply_path"
    assert skip_param_for(by_action["check_nerfstudio_environment"]) == ""
    assert skip_param_for(by_action["open_nerfstudio_viewer"]) == ""


def test_wait_gate_not_needed_when_path_already_confirmed(tmp_path):
    existing = tmp_path / "map.ply"
    _write_ply(existing)
    wait = next(step for step in get_profile_steps(DEFAULT_PROFILE) if step.action == "wait_for_manual_path")
    params = initialize_operator_inputs({})
    params.update(confirm_updates(params, wait.skip_param, str(existing), skipped=True, step_key=wait.key))
    assert not gate_needed(wait, params)


def test_validate_robot_map_requires_ply_or_pcd(tmp_path):
    bad = tmp_path / "map.bin"
    bad.write_bytes(b"x")
    ok, reason = validate_result_path("global_map_path", str(bad))
    assert not ok
    assert ".ply" in reason
    assert ".pcd" in reason

    good_ply = tmp_path / "map.ply"
    _write_ply(good_ply)
    ok, reason = validate_result_path("global_map_path", str(good_ply))
    assert ok

    good_pcd = tmp_path / "global_map.pcd"
    good_pcd.write_bytes(b"# .PCD v0.7 - Point Cloud Data file format\n")
    ok, reason = validate_result_path("global_map_path", str(good_pcd))
    assert ok


def test_validate_uav_capture_requires_png_folder(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    ok, reason = validate_result_path("nerfstudio_input_path", str(empty))
    assert not ok
    assert "PNG" in reason

    not_dir = tmp_path / "frame_00001.png"
    not_dir.write_bytes(b"png")
    ok, reason = validate_result_path("nerfstudio_input_path", str(not_dir))
    assert not ok

    folder = tmp_path / "UAV images"
    folder.mkdir()
    for index in range(1, 4):
        (folder / f"frame_{index:05d}.png").write_bytes(b"png")
    ok, reason = validate_result_path("nerfstudio_input_path", str(folder))
    assert ok


def _make_colmap_output(root) -> None:
    (root / "transforms.json").write_text('{"frames":[{"file_path":"images/frame_00001.png"}]}', encoding="utf-8")
    (root / "colmap" / "sparse" / "0").mkdir(parents=True)
    (root / "colmap" / "database.db").write_bytes(b"db")
    (root / "sparse_pc.ply").write_bytes(b"ply")
    for name in ("images", "images_2", "images_4", "images_8"):
        folder = root / name
        folder.mkdir()
        (folder / "frame_00001.png").write_bytes(b"png")


def test_validate_colmap_output_requires_alignment_layout(tmp_path):
    incomplete = tmp_path / "only_transforms"
    incomplete.mkdir()
    (incomplete / "transforms.json").write_text("{}", encoding="utf-8")
    ok, reason = validate_result_path("nerfstudio_output_dir", str(incomplete))
    assert not ok
    assert "images" in reason.lower() or "aligned" in reason.lower()

    missing_colmap = tmp_path / "no_colmap"
    missing_colmap.mkdir()
    (missing_colmap / "transforms.json").write_text("{}", encoding="utf-8")
    images = missing_colmap / "images"
    images.mkdir()
    (images / "frame_00001.png").write_bytes(b"png")
    ok, reason = validate_result_path("nerfstudio_output_dir", str(missing_colmap))
    assert not ok
    assert "colmap" in reason.lower()

    good = tmp_path / "after COLMAP"
    good.mkdir()
    _make_colmap_output(good)
    ok, reason = validate_result_path("nerfstudio_output_dir", str(good))
    assert ok, reason


def test_validate_segmentation_requires_ply(tmp_path):
    bad = tmp_path / "tree.bin"
    bad.write_bytes(b"x")
    ok, reason = validate_result_path("segmented_ply_path", str(bad))
    assert not ok
    assert ".ply" in reason

    good = tmp_path / "tree_segment.ply"
    _write_ply(good)
    ok, reason = validate_result_path("segmented_ply_path", str(good))
    assert ok
