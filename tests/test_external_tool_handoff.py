from __future__ import annotations

from pathlib import Path
from threading import Event

from src.integrations.command import CommandRunner
from src.integrations.external_tools import ExternalToolAdapter


def test_external_tool_stage_dry_run_constructs_cli_command(tmp_path: Path) -> None:
    settings = {
        "external_tools": {
            "stages": {
                "preprocess": {
                    "enabled": True,
                    "mode": "cli",
                    "cwd": "{run_dir}",
                    "command": ["python", "tool.py", "--input", "{nerfstudio_input_path}"],
                }
            }
        }
    }
    runner = CommandRunner(tmp_path, dry_run=True)
    adapter = ExternalToolAdapter(settings, runner, tmp_path)

    receipt = adapter.run_stage(
        {"external_tool_stage": "preprocess", "nerfstudio_input_path": "D:/input.mp4"},
        timeout_s=60,
    )

    assert receipt.ok
    assert receipt.evidence["argv"] == ["python", "tool.py", "--input", "D:/input.mp4"]
    assert receipt.evidence["cwd"] == str(tmp_path)


def test_manual_handoff_reads_returned_path(tmp_path: Path) -> None:
    data = tmp_path / "input.mp4"
    data.write_bytes(b"0" * 4096)
    runner = CommandRunner(tmp_path, dry_run=False, stop_event=Event())
    adapter = ExternalToolAdapter({}, runner, tmp_path, stop_event=Event())
    handoff = tmp_path / "handoff" / "nerfstudio_input_path"
    handoff.mkdir(parents=True)
    (handoff / "resume_path.txt").write_text(str(data), encoding="utf-8")

    receipt = adapter.wait_for_manual_data_path(
        {
            "manual_handoff_target_param": "nerfstudio_input_path",
            "manual_handoff_timeout_s": 1,
            "manual_handoff_poll_s": 0.2,
        },
        timeout_s=1,
    )

    assert receipt.ok
    assert receipt.evidence["parameter_updates"] == {"nerfstudio_input_path": str(data)}
