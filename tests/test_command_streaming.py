from __future__ import annotations

import sys
from pathlib import Path

from src.integrations.command import CommandRunner


def test_command_runner_drains_both_streams_and_emits_live_output(tmp_path: Path):
    seen = []
    runner = CommandRunner(
        tmp_path,
        output_callback=lambda label, stream, text: seen.append((label, stream, text)),
    )
    result = runner.run(
        [
            sys.executable,
            "-c",
            "import sys; print('hello-out', flush=True); print('hello-err', file=sys.stderr, flush=True)",
        ],
        cwd=tmp_path,
        timeout_s=10,
        label="probe",
    )
    assert result.ok
    assert "hello-out" in result.stdout
    assert "hello-err" in result.stderr
    assert ("probe", "stdout", "hello-out") in seen
    assert ("probe", "stderr", "hello-err") in seen
    assert Path(result.log_path).exists()
