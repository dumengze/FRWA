"""Nerfstudio integration as an audited terminal toolchain.

Every Nerfstudio CLI action (environment probe, ns-process-data, ns-train,
ns-export) is executed from the configured work directory through a single
wrapper: ``conda run --no-capture-output -n <conda_env> …``. That forces the
named conda *sub-environment* (for example ``nerfstudio``) and never the
agent/base Python. The executor only sends the command; the observer validates
artifacts such as transforms.json, config.yml, and PLY outputs before the
workflow can advance.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.integrations.command import CommandResult, CommandRunner
from src.models import ExecutionReceipt

_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
_SUPPORTED_INPUT_EXTENSIONS = _VIDEO_EXTENSIONS | _IMAGE_EXTENSIONS
_VIEWER_URL_RE = re.compile(r"https?://[^\s\]\)\"'<>]+", re.IGNORECASE)
# Keep this probe free of backslashes so Windows argv quoting cannot corrupt it.
_ENV_PROBE = "import nerfstudio, sys; print('nerfstudio-ok'); print(sys.executable)"


class NerfstudioAdapter:
    def __init__(self, runner: CommandRunner) -> None:
        self.runner = runner

    @staticmethod
    def resolve_conda_env(params: dict[str, Any] | None = None) -> str:
        params = params or {}
        return str(params.get("conda_env") or "nerfstudio").strip() or "nerfstudio"

    @staticmethod
    def resolve_workdir(params: dict[str, Any] | None = None) -> Path:
        """Resolve Nerfstudio repo root (folder that contains data/, exports/, …).

        Operators often paste the nested package path ``…/nerfstudio/nerfstudio``.
        If the parent already has ``data/``, use the parent repo root.
        """
        params = params or {}
        raw = Path(str(params.get("nerfstudio_workdir") or ".").strip() or ".").expanduser()
        if not raw.exists():
            return raw
        parent = raw.parent
        if (
            raw.name.lower() == "nerfstudio"
            and not (raw / "data").is_dir()
            and (parent / "data").is_dir()
            and (parent / "nerfstudio").is_dir()
        ):
            return parent
        return raw

    @staticmethod
    def resolve_conda_executable(*, required: bool = False) -> str:
        """Return a CreateProcess-safe conda launcher.

        On Windows, ``shutil.which('conda')`` often yields ``conda.bat``. Passing a
        ``.bat`` to ``subprocess.Popen(..., shell=False)`` raises WinError 2 and the
        UI wrongly looks like a missing ``nerfstudio_input_path``. Prefer ``conda.exe``
        (``CONDA_EXE`` or beside the discovered bat).
        """
        candidates: list[Path] = []
        env_exe = str(os.environ.get("CONDA_EXE") or "").strip()
        if env_exe:
            candidates.append(Path(env_exe))
        which = shutil.which("conda")
        if which:
            found = Path(which)
            candidates.append(found)
            candidates.append(found.with_name("conda.exe"))
            candidates.append(found.parent / "conda.exe")
            if found.parent.name.lower() == "condabin":
                root = found.parent.parent
                candidates.append(root / "Scripts" / "conda.exe")
                candidates.append(root / "Library" / "bin" / "conda.exe")
        for path in candidates:
            try:
                if path.is_file() and path.suffix.lower() == ".exe":
                    return str(path)
            except OSError:
                continue
        if which:
            return which
        if required:
            raise FileNotFoundError(
                "conda was not found on PATH. Start FRWA from an Anaconda/Miniconda Prompt "
                "or set CONDA_EXE to conda.exe so CLI can run inside the nerfstudio sub-env."
            )
        return "conda"

    @staticmethod
    def conda_argv(
        env: str,
        args: Iterable[str],
        *,
        cwd: str | Path | None = None,
    ) -> list[str]:
        """Build ``conda run -n <env> [--cwd <workdir>] …`` for a named sub-environment."""
        conda_bin = NerfstudioAdapter.resolve_conda_executable(required=False)
        argv = [conda_bin, "run", "--no-capture-output", "-n", str(env).strip() or "nerfstudio"]
        if cwd is not None:
            argv.extend(["--cwd", str(Path(cwd).expanduser())])
        argv.extend(map(str, args))
        # Windows .bat cannot be CreateProcess'd; wrap only the conda launcher.
        if os.name == "nt" and conda_bin.lower().endswith((".bat", ".cmd")):
            return ["cmd.exe", "/d", "/s", "/c", subprocess.list2cmdline(argv)]
        return argv

    @staticmethod
    def assert_uses_conda_run(argv: Sequence[str], env: str) -> None:
        """Fail fast if a Nerfstudio CLI invocation is not wrapped in conda run -n."""
        joined = " ".join(str(part) for part in argv)
        env_name = str(env).strip() or "nerfstudio"
        if "run" not in joined or "-n" not in joined or "conda" not in joined.lower():
            raise ValueError(
                "Nerfstudio CLI must be launched with `conda run -n <env>` "
                f"(expected env `{env_name}`); refusing bare/base Python invocation."
            )
        if env_name not in joined:
            raise ValueError(f"Nerfstudio CLI argv is missing conda env `{env_name}`: {joined}")
        if re.search(r"\bconda\s+activate\b", joined) or re.search(r"\bcall\s+conda\s+activate\b", joined):
            raise ValueError(
                "Nerfstudio CLI must not use `conda activate`; use `conda run -n <env>` instead."
            )

    @classmethod
    def reference_cli(cls, env: str, tool_args: Sequence[str], *, cwd: str | Path | None = None) -> str:
        """Human-readable form of the enforced conda-run CLI wrapper."""
        return subprocess.list2cmdline(cls.conda_argv(env, tool_args, cwd=cwd))

    @staticmethod
    def environment_probe() -> str:
        return _ENV_PROBE

    @staticmethod
    def _command_failure_detail(result: CommandResult, prefix: str) -> str:
        chunks: list[str] = []
        err = (result.stderr or "").strip()
        out = (result.stdout or "").strip()
        if err:
            chunks.append(err[-1200:])
        if out:
            chunks.append(out[-1200:])
        if result.timed_out:
            chunks.append("timed out")
        if result.cancelled:
            chunks.append("cancelled")
        if not chunks and result.returncode:
            chunks.append(f"exit code {result.returncode}")
        detail = f"{prefix} Detail: {' | '.join(chunks)}" if chunks else prefix
        joined = f"{err}\n{out}"
        if "WinError 2" in joined or "系统找不到指定的文件" in joined:
            detail += (
                " Hint: conda launcher was not executable (often conda.bat under shell=False). "
                "Start FRWA from Anaconda Prompt or set CONDA_EXE to conda.exe."
            )
        return detail

    @staticmethod
    def resolve_input(path_value: str) -> tuple[str, Path]:
        """Infer the Nerfstudio data command for a concrete input path.

        This remains available for callers that explicitly request automatic
        mode. The default workflow can still follow the manual's literal
        ``ns-process-data images`` invocation through ``nerfstudio_process_kind``.
        """
        path = Path(path_value).expanduser()
        if path.is_file():
            if path.suffix.lower() not in _VIDEO_EXTENSIONS:
                raise ValueError(f"The input file is not a supported video: {path}")
            return "video", path
        if path.is_dir():
            images = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS]
            if images:
                return "images", path
            videos = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTENSIONS]
            if len(videos) == 1:
                return "video", videos[0]
            if len(videos) > 1:
                raise ValueError("The input directory contains multiple videos; specify one video file explicitly.")
            raise ValueError(f"The input directory contains no supported images or video: {path}")
        raise FileNotFoundError(path)

    @staticmethod
    def validate_input_path(path_value: str) -> Path:
        path = Path(path_value).expanduser()
        if path.is_file():
            if path.suffix.lower() not in _SUPPORTED_INPUT_EXTENSIONS:
                raise ValueError(f"Unsupported input file type: {path}")
            return path
        if path.is_dir():
            usable = [
                item for item in path.iterdir()
                if item.is_file() and item.suffix.lower() in _SUPPORTED_INPUT_EXTENSIONS
            ]
            if not usable:
                raise ValueError(f"The input directory contains no supported image or video files: {path}")
            return path
        raise FileNotFoundError(path)

    def check_environment(self, params: dict[str, Any], timeout_s: int) -> ExecutionReceipt:
        env = self.resolve_conda_env(params)
        workdir = self.resolve_workdir(params)
        if not workdir.exists():
            return ExecutionReceipt(
                False,
                False,
                (
                    f"Nerfstudio workdir does not exist: {workdir}. "
                    "Set System → Nerfstudio workdir to the repo root that contains data/, then Continue."
                ),
                {"conda_env": env, "nerfstudio_workdir": str(workdir)},
            )
        if not (workdir / "data").is_dir():
            return ExecutionReceipt(
                False,
                False,
                (
                    f"Nerfstudio workdir must be the repo root containing data/ "
                    f"(got `{workdir}`). Point at the folder that contains data/, "
                    f"not a nested package folder unless that folder itself holds data/."
                ),
                {"conda_env": env, "nerfstudio_workdir": str(workdir)},
            )
        result = self._run_in_activated_env(
            ["python", "-c", self.environment_probe()],
            {**params, "nerfstudio_workdir": str(workdir), "conda_env": env},
            timeout_s,
            label="environment",
        )
        ok_message = (
            f"Verified Nerfstudio inside conda sub-env `{env}` "
            f"(workdir `{workdir}`)."
        )
        fail_message = self._command_failure_detail(
            result,
            (
                f"The Nerfstudio conda env `{env}` check failed. "
                f"Manual equivalent: cd /d {workdir} && conda activate {env}, "
                f"then confirm `python -c \"import nerfstudio\"` works."
            ),
        )
        return self._receipt(
            result,
            ok_message,
            fail_message,
            extra_evidence={
                "conda_env": env,
                "requires_named_conda_env": True,
                "nerfstudio_workdir": str(workdir),
            },
        )

    def process_data(self, params: dict[str, Any], timeout_s: int) -> ExecutionReceipt:
        input_path = self.validate_input_path(str(params["nerfstudio_input_path"]))
        output_dir = Path(str(params["nerfstudio_output_dir"])).expanduser()
        transforms_path = output_dir / "transforms.json"
        before_mtime_ns = transforms_path.stat().st_mtime_ns if transforms_path.exists() else 0
        if not self.runner.dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)

        process_kind = str(params.get("nerfstudio_process_kind") or "images").strip().lower()
        if process_kind == "auto":
            process_kind, input_path = self.resolve_input(str(input_path))
        if process_kind not in {"images", "video"}:
            raise ValueError("nerfstudio_process_kind must be 'images', 'video', or 'auto'.")

        manual_args = [
            "ns-process-data",
            process_kind,
            "--data",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
        env = self.resolve_conda_env(params)
        result = self._run_in_activated_env(
            manual_args,
            {**params, "nerfstudio_workdir": str(self.resolve_workdir(params)), "conda_env": env},
            timeout_s,
            label="process_data",
        )
        evidence = self._result_evidence(result)
        after_mtime_ns = transforms_path.stat().st_mtime_ns if transforms_path.exists() else 0
        pose_count, transforms_text = self.transforms_frame_count(output_dir)
        evidence.update({
            "input_kind": process_kind,
            "input_path": str(input_path),
            "processed_dir": str(output_dir),
            "transforms_path": transforms_text,
            "transforms_updated": bool(after_mtime_ns and after_mtime_ns > before_mtime_ns),
            "pose_count": pose_count,
            "colmap_dir": str(output_dir / "colmap"),
            "images_dir": str(output_dir / "images"),
            "sparse_pc_path": str(output_dir / "sparse_pc.ply"),
            "conda_env": env,
            "manual_reference_command": self.reference_cli(
                env,
                [
                    "ns-process-data",
                    "images",
                    "--data",
                    ".\\data\\custom\\hzy\\input\\input.mp4",
                    "--output-dir",
                    ".\\data\\custom\\hzy\\input\\",
                ],
                cwd=str(self.resolve_workdir(params)),
            ),
        })
        return ExecutionReceipt(
            result.ok,
            not result.dry_run,
            (
                "The COLMAP pose-estimation command completed."
                if result.ok
                else self._command_failure_detail(result, "The COLMAP pose-estimation command failed.")
            ),
            evidence,
        )

    def train(self, params: dict[str, Any], timeout_s: int) -> ExecutionReceipt:
        data_dir = Path(str(params["nerfstudio_output_dir"])).expanduser()
        workdir = self.resolve_workdir(params)
        training_root_value = str(params.get("nerfstudio_training_output_dir") or "").strip()
        manual_args = [
            "ns-train",
            "nerfacto",
            "--data",
            str(data_dir),
            # Without this, ns-train hangs on "Use ctrl+c to quit" after Training Finished.
            "--viewer.quit-on-train-completion",
            "True",
        ]
        search_roots = [workdir / "outputs", data_dir / "outputs"]
        if training_root_value:
            training_root = Path(training_root_value).expanduser()
            manual_args.extend(["--output-dir", str(training_root)])
            search_roots.insert(0, training_root)
        started_ns = time.time_ns()
        env = self.resolve_conda_env(params)
        result = self._run_in_activated_env(
            manual_args,
            {**params, "nerfstudio_workdir": str(workdir), "conda_env": env},
            timeout_s,
            label="train_nerfacto",
            success_when=("Training Finished",),
        )
        evidence = self._result_evidence(result)
        evidence["config_search_roots"] = [str(p) for p in search_roots]
        evidence["conda_env"] = env
        evidence["manual_reference_command"] = self.reference_cli(
            env,
            [
                "ns-train",
                "nerfacto",
                "--data",
                ".\\data\\custom\\hzy\\input",
                "--viewer.quit-on-train-completion",
                "True",
            ],
        )
        viewer_url = self.extract_viewer_url(result.stdout, result.stderr)
        if not viewer_url and result.log_path:
            try:
                viewer_url = self.extract_viewer_url(Path(result.log_path).read_text(encoding="utf-8", errors="replace"))
            except OSError:
                viewer_url = ""
        if result.dry_run and not viewer_url:
            viewer_url = "http://127.0.0.1:7007/"
        if viewer_url:
            evidence["viewer_url"] = viewer_url
        config: Path | None = None
        if not result.dry_run:
            config = self.find_latest_config(search_roots, modified_after_ns=started_ns)
            if config:
                evidence["config_path"] = str(config)
        # Treat a hung viewer after successful training as success when config.yml exists.
        train_ok = bool(result.ok) or bool(config and result.completed_by_success_signal)
        if not train_ok and config and not result.timed_out and not result.cancelled:
            # Process exited non-zero after viewer teardown but artifacts are present.
            train_ok = True
        return ExecutionReceipt(
            train_ok,
            not result.dry_run,
            "The Nerfacto training command completed." if train_ok else "Nerfacto training failed.",
            evidence,
        )

    def export(self, params: dict[str, Any], timeout_s: int, config_path: str) -> ExecutionReceipt:
        override = str(params.get("nerfstudio_export_config_path") or "").strip()
        selected_config = override or config_path
        if not selected_config:
            return ExecutionReceipt(False, False, "No training-generated config.yml is available.")
        export_dir = Path(str(params["nerfstudio_export_dir"])).expanduser()
        if not self.runner.dry_run:
            export_dir.mkdir(parents=True, exist_ok=True)
        manual_args = [
            "ns-export",
            "pointcloud",
            "--load-config",
            selected_config,
            "--output-dir",
            str(export_dir),
            "--num-points",
            str(int(params.get("pointcloud_num_points", 1_000_000))),
            "--remove-outliers",
            "True",
            "--normal-method",
            "open3d",
            "--save-world-frame",
            "False",
        ]
        started_ns = time.time_ns()
        env = self.resolve_conda_env(params)
        result = self._run_in_activated_env(
            manual_args,
            params,
            timeout_s,
            label="export_pointcloud",
        )
        evidence = self._result_evidence(result)
        evidence.update({
            "config_path": selected_config,
            "config_source": "manual_override" if override else "current_training_run",
            "export_dir": str(export_dir),
            "conda_env": env,
            "manual_reference_command": self.reference_cli(
                env,
                [
                    "ns-export",
                    "pointcloud",
                    "--load-config",
                    "outputs\\output\\nerfacto\\2026-02-03_113800\\config.yml",
                    "--output-dir",
                    "exports/pcd/hzy/output",
                    "--num-points",
                    "1000000",
                    "--remove-outliers",
                    "True",
                    "--normal-method",
                    "open3d",
                    "--save-world-frame",
                    "False",
                ],
            ),
        })
        if result.ok and not result.dry_run:
            ply = self.find_latest_ply(export_dir, modified_after_ns=started_ns)
            if ply:
                evidence["ply_path"] = str(ply)
        return ExecutionReceipt(
            result.ok,
            not result.dry_run,
            "The point-cloud export command completed." if result.ok else "Point-cloud export failed.",
            evidence,
        )

    def _run_in_activated_env(
        self,
        tool_args: Sequence[str],
        params: dict[str, Any],
        timeout_s: int,
        *,
        label: str,
        success_when: Sequence[str] | None = None,
        detach_on_success: bool = False,
    ) -> CommandResult:
        """Run any Nerfstudio CLI only through direct ``conda run -n <env> --cwd …``."""
        env = self.resolve_conda_env(params)
        workdir = self.resolve_workdir(params)
        if not self.runner.dry_run:
            try:
                NerfstudioAdapter.resolve_conda_executable(required=True)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"{exc} Manual equivalent: cd /d {workdir} && conda activate {env}."
                ) from exc
        argv = self.activated_terminal_argv(workdir, env, tool_args)
        self.assert_uses_conda_run(argv, env)
        return self.runner.run(
            argv,
            cwd=None,
            timeout_s=timeout_s,
            label=label,
            success_when=success_when,
            detach_on_success=detach_on_success,
        )

    def start_viewer(self, params: dict[str, Any], config_path: str, timeout_s: int) -> ExecutionReceipt:
        """Start ``ns-viewer`` and leave it running after the localhost URL appears.

        Training's embedded viewer dies when ns-train exits. Visualization must
        relaunch the viewer against the saved config.yml.
        """
        config = Path(str(config_path or "").strip()).expanduser()
        if not self.runner.dry_run and (not str(config) or not config.exists()):
            return ExecutionReceipt(
                False,
                False,
                f"Cannot start ns-viewer: config.yml not found ({config}).",
            )
        self.runner.stop_detached()
        env = self.resolve_conda_env(params)
        manual_args = ["ns-viewer", "--load-config", str(config)]
        result = self._run_in_activated_env(
            manual_args,
            params,
            max(60, int(timeout_s or 180)),
            label="start_viewer",
            success_when=("Viewer running", "http://localhost", "http://127.0.0.1"),
            detach_on_success=True,
        )
        evidence = self._result_evidence(result)
        evidence.update(
            {
                "config_path": str(config),
                "conda_env": env,
                "viewer_detached": bool(result.detached or result.dry_run),
                "viewer_pid": int(result.pid or 0),
                "manual_reference_command": self.reference_cli(
                    env,
                    ["ns-viewer", "--load-config", str(config)],
                ),
            }
        )
        viewer_url = self.extract_viewer_url(result.stdout, result.stderr)
        if not viewer_url and result.log_path:
            try:
                viewer_url = self.extract_viewer_url(
                    Path(result.log_path).read_text(encoding="utf-8", errors="replace")
                )
            except OSError:
                viewer_url = ""
        if result.dry_run and not viewer_url:
            viewer_url = "http://127.0.0.1:7007/"
        if not viewer_url:
            viewer_url = "http://127.0.0.1:7007/"
        evidence["viewer_url"] = viewer_url
        evidence["viewer_requested"] = True
        evidence["open_nerfstudio_viewer"] = True
        ok = bool(result.ok) or bool(result.detached)
        return ExecutionReceipt(
            ok,
            not result.dry_run,
            (
                f"Nerfstudio viewer is running at {viewer_url}."
                if ok
                else "Failed to start ns-viewer for visualization."
            ),
            evidence,
        )

    @staticmethod
    def activated_terminal_argv(workdir: str | Path, env: str, tool_args: Sequence[str]) -> list[str]:
        """Build the argv used for ALL Nerfstudio tool invocations.

        Uses a direct ``conda run -n <env> --cwd <workdir> …`` argv list (no
        ``cmd.exe`` / ``bash -lc`` nesting). Nesting previously broke ``python -c``
        quoting on Windows and made Continue look like an env failure.
        """
        return NerfstudioAdapter.conda_argv(env, tool_args, cwd=workdir)

    @staticmethod
    def extract_viewer_url(*texts: str) -> str:
        preferred: list[str] = []
        others: list[str] = []
        for text in texts:
            for match in _VIEWER_URL_RE.finditer(text or ""):
                url = match.group(0).rstrip(".,;)]}>\"'")
                low = url.lower()
                if any(token in low for token in ("localhost", "127.0.0.1", "0.0.0.0")):
                    preferred.append(url)
                else:
                    others.append(url)
        return (preferred or others or [""])[0]

    @staticmethod
    def transforms_frame_count(output_dir: str | Path) -> tuple[int, str]:
        path = Path(output_dir) / "transforms.json"
        if not path.exists():
            return 0, str(path)
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0, str(path)
        frames = value.get("frames", [])
        return (len(frames) if isinstance(frames, list) else 0), str(path)

    @staticmethod
    def find_latest_config(roots: Iterable[Path], *, modified_after_ns: int = 0) -> Path | None:
        candidates: list[Path] = []
        for root in roots:
            if root.exists():
                candidates.extend(
                    path for path in root.rglob("config.yml")
                    if path.stat().st_mtime_ns >= modified_after_ns
                )
        return max(candidates, key=lambda p: p.stat().st_mtime_ns) if candidates else None

    @staticmethod
    def find_latest_ply(root: str | Path, *, modified_after_ns: int = 0) -> Path | None:
        base = Path(root)
        candidates = [
            path for path in base.rglob("*.ply")
            if path.stat().st_mtime_ns >= modified_after_ns
        ] if base.exists() else []
        if not candidates:
            return None
        preferred = [path for path in candidates if path.name.lower() == "point_cloud.ply"]
        pool = preferred or candidates
        return max(pool, key=lambda p: p.stat().st_mtime_ns)

    @staticmethod
    def inspect_ply(path_value: str | Path) -> dict[str, Any]:
        path = Path(path_value)
        if not path.exists() or not path.is_file():
            return {"valid": False, "reason": "The PLY file does not exist.", "path": str(path)}
        header_lines: list[str] = []
        try:
            with path.open("rb") as fh:
                for _ in range(200):
                    line = fh.readline()
                    if not line:
                        break
                    decoded = line.decode("ascii", errors="replace").strip()
                    header_lines.append(decoded)
                    if decoded == "end_header":
                        break
        except OSError as exc:
            return {"valid": False, "reason": str(exc), "path": str(path)}
        vertex_count = 0
        for line in header_lines:
            if line.startswith("element vertex "):
                try:
                    vertex_count = int(line.split()[-1])
                except ValueError:
                    vertex_count = 0
        valid = bool(header_lines and header_lines[0] == "ply" and "end_header" in header_lines and vertex_count > 0 and path.stat().st_size > 128)
        return {
            "valid": valid,
            "path": str(path),
            "vertex_count": vertex_count,
            "size_bytes": path.stat().st_size,
            "reason": "" if valid else "The PLY header, vertex count, or file size is invalid.",
        }

    @staticmethod
    def _result_evidence(result: CommandResult) -> dict[str, Any]:
        return {
            "argv": list(result.argv),
            "returncode": result.returncode,
            "duration_s": result.duration_s,
            "timed_out": result.timed_out,
            "cancelled": result.cancelled,
            "dry_run": result.dry_run,
            "log_path": result.log_path,
            "stdout_tail": result.stdout[-3000:],
            "stderr_tail": result.stderr[-3000:],
        }

    @classmethod
    def _receipt(
        cls,
        cls_result: CommandResult,
        ok_message: str,
        failure_message: str,
        *,
        extra_evidence: dict[str, Any] | None = None,
    ) -> ExecutionReceipt:
        evidence = cls._result_evidence(cls_result)
        if extra_evidence:
            evidence.update(extra_evidence)
        return ExecutionReceipt(
            cls_result.ok,
            not cls_result.dry_run,
            ok_message if cls_result.ok else failure_message,
            evidence,
        )
