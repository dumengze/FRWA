"""Shell-free subprocess execution with live output and durable logs.

Long Nerfstudio jobs can emit enough output to fill an OS pipe. The runner drains
stdout and stderr concurrently while the process is alive, preventing the deadlock
that occurs when output is only read after ``poll()`` finishes.
"""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Callable, IO, Sequence


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    cancelled: bool = False
    dry_run: bool = False
    log_path: str = ""
    completed_by_success_signal: bool = False
    detached: bool = False
    pid: int = 0

    @property
    def ok(self) -> bool:
        if self.dry_run or self.completed_by_success_signal:
            return True
        return not self.timed_out and not self.cancelled and self.returncode == 0


class CommandRunner:
    def __init__(
        self,
        run_dir: Path,
        *,
        dry_run: bool = False,
        stop_event: Event | None = None,
        output_callback: Callable[[str, str, str], None] | None = None,
        tail_lines: int = 4000,
    ) -> None:
        self.log_dir = run_dir / "commands"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.stop_event = stop_event or Event()
        self.output_callback = output_callback
        self.tail_lines = max(100, int(tail_lines))
        self._counter = 0
        self._detached_processes: list[subprocess.Popen[str]] = []

    def stop_detached(self) -> None:
        for process in list(self._detached_processes):
            self._terminate_tree(process)
        self._detached_processes.clear()

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: str | Path | None,
        timeout_s: int,
        label: str,
        success_when: Sequence[str] | None = None,
        detach_on_success: bool = False,
    ) -> CommandResult:
        clean = tuple(str(part) for part in argv)
        if not clean or any("\x00" in part for part in clean):
            raise ValueError("Invalid command arguments")
        self._counter += 1
        log_path = self.log_dir / f"{self._counter:03d}_{label}.log"
        success_markers = tuple(str(item) for item in (success_when or ()) if str(item).strip())
        if self.dry_run:
            text = "DRY RUN\nargv=" + repr(clean) + "\ncwd=" + repr(str(cwd or "")) + "\n"
            log_path.write_text(text, encoding="utf-8")
            self._emit(label, "system", text.strip())
            return CommandResult(clean, 0, text, "", 0.0, dry_run=True, log_path=str(log_path))

        started = time.monotonic()
        creation: dict[str, object] = {}
        if os.name == "nt":
            creation["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            creation["start_new_session"] = True
        child_env = os.environ.copy()
        # Make training / CLI completion markers visible promptly over pipes.
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        try:
            process = subprocess.Popen(
                list(clean),
                cwd=str(cwd) if cwd else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                shell=False,
                env=child_env,
                **creation,
            )
        except OSError as exc:
            result = CommandResult(clean, 127, "", str(exc), 0.0, log_path=str(log_path))
            self._write_terminal_log(log_path, result)
            self._emit(label, "stderr", str(exc))
            return result

        output_queue: queue.Queue[tuple[str, str | None]] = queue.Queue()
        stdout_tail: deque[str] = deque(maxlen=self.tail_lines)
        stderr_tail: deque[str] = deque(maxlen=self.tail_lines)

        def reader(stream_name: str, stream: IO[str] | None) -> None:
            if stream is None:
                output_queue.put((stream_name, None))
                return
            try:
                for line in iter(stream.readline, ""):
                    output_queue.put((stream_name, line))
            finally:
                try:
                    stream.close()
                except OSError:
                    pass
                output_queue.put((stream_name, None))

        threads = [
            threading.Thread(target=reader, args=("stdout", process.stdout), daemon=True),
            threading.Thread(target=reader, args=("stderr", process.stderr), daemon=True),
        ]
        for thread in threads:
            thread.start()

        timed_out = False
        cancelled = False
        success_signaled = False
        detached = False
        closed_streams: set[str] = set()
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write(f"argv={clean!r}\ncwd={str(cwd or '')!r}\n\n")
            log.flush()
            while process.poll() is None or len(closed_streams) < 2 or not output_queue.empty():
                if detached:
                    break
                if process.poll() is None:
                    if self.stop_event.is_set():
                        cancelled = True
                        self._terminate_tree(process)
                    elif time.monotonic() - started > timeout_s:
                        timed_out = True
                        self._terminate_tree(process)
                try:
                    stream_name, line = output_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    closed_streams.add(stream_name)
                    continue
                target = stdout_tail if stream_name == "stdout" else stderr_tail
                target.append(line)
                log.write(f"[{stream_name}] {line}")
                log.flush()
                self._emit(label, stream_name, line.rstrip("\r\n"))
                # ns-train keeps the viewer alive after "Training Finished"; stop so the mission can advance.
                # ns-viewer should stay up after the URL appears (detach_on_success).
                if (
                    not success_signaled
                    and not cancelled
                    and success_markers
                    and any(marker in line for marker in success_markers)
                ):
                    success_signaled = True
                    timed_out = False
                    if detach_on_success:
                        detached = True
                        self._detached_processes.append(process)
                        log.write("[system] success marker matched; leaving process running (detached viewer)\n")
                        log.flush()
                        self._emit(label, "system", "Viewer is up; leaving ns-viewer running in the background.")
                        break
                    log.write("[system] success marker matched; terminating process so the next step can start\n")
                    log.flush()
                    self._emit(label, "system", "Training finished marker seen; ending ns-train so the next step can start.")
                    self._terminate_tree(process)

            if not detached:
                for thread in threads:
                    thread.join(timeout=1)
                returncode = process.wait(timeout=2) if process.poll() is None else int(process.returncode or 0)
            else:
                returncode = 0
            if success_signaled:
                returncode = 0
            duration = time.monotonic() - started
            log.write(
                f"\nreturncode={returncode}\nduration_s={duration:.3f}"
                f"\ntimed_out={timed_out}\ncancelled={cancelled}"
                f"\ncompleted_by_success_signal={success_signaled}\ndetached={detached}\n"
            )

        return CommandResult(
            clean,
            int(returncode),
            "".join(stdout_tail),
            "".join(stderr_tail),
            duration,
            timed_out=timed_out,
            cancelled=cancelled,
            log_path=str(log_path),
            completed_by_success_signal=success_signaled,
            detached=detached,
            pid=int(process.pid or 0),
        )

    def _emit(self, label: str, stream: str, text: str) -> None:
        if self.output_callback and text:
            try:
                self.output_callback(label, stream, text)
            except Exception:
                # UI callbacks must never break the external command.
                pass

    @staticmethod
    def _terminate_tree(process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=8,
                )
            else:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            try:
                process.kill()
            except OSError:
                pass

    @staticmethod
    def _write_terminal_log(path: Path, result: CommandResult) -> None:
        path.write_text(
            "argv=" + repr(result.argv)
            + f"\nreturncode={result.returncode}\nduration_s={result.duration_s:.3f}"
            + f"\ntimed_out={result.timed_out}\ncancelled={result.cancelled}"
            + "\n\n[stdout]\n" + result.stdout
            + "\n\n[stderr]\n" + result.stderr,
            encoding="utf-8",
        )
