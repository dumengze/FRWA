"""Runtime dependency and environment checks used by the GUI and CLI."""

from __future__ import annotations

import importlib.util
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

SUPPORTED_PYTHON = (3, 11)
SUPPORTED_CUDA_MAJOR_MINOR = "12.8"


@dataclass(frozen=True)
class DependencyStatus:
    name: str
    import_name: str
    installed: bool
    required_for_live: bool
    purpose: str


def _has_module(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def _run_command(args: list[str], timeout_s: int = 6) -> dict[str, Any]:
    exe = shutil.which(args[0])
    if not exe:
        return {"available": False, "path": "", "stdout": "", "stderr": "", "returncode": None}
    try:
        completed = subprocess.run(
            [exe, *args[1:]],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "available": True,
            "path": exe,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
            "returncode": completed.returncode,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": True,
            "path": exe,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "returncode": None,
        }


def _extract_cuda_release(text: str) -> str:
    match = re.search(r"release\s+([0-9]+\.[0-9]+)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", text, flags=re.IGNORECASE)
    return match.group(1) if match else ""


def python_status() -> dict[str, Any]:
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    expected = f"{SUPPORTED_PYTHON[0]}.{SUPPORTED_PYTHON[1]}.x"
    ok = sys.version_info[:2] == SUPPORTED_PYTHON
    return {
        "version": version,
        "executable": sys.executable,
        "expected": expected,
        "ok": ok,
    }


def cuda_report() -> dict[str, Any]:
    """Return CUDA and PyTorch GPU visibility without making CUDA mandatory for the UI."""
    nvcc = _run_command(["nvcc", "--version"])
    nvidia_smi = _run_command(["nvidia-smi"])
    nvcc_text = "\n".join(part for part in (nvcc.get("stdout", ""), nvcc.get("stderr", "")) if part)
    smi_text = "\n".join(part for part in (nvidia_smi.get("stdout", ""), nvidia_smi.get("stderr", "")) if part)
    nvcc_release = _extract_cuda_release(nvcc_text)
    driver_cuda = _extract_cuda_release(smi_text)

    torch_info: dict[str, Any] = {"installed": False, "cuda_available": False}
    if _has_module("torch"):
        try:
            import torch  # type: ignore

            torch_info = {
                "installed": True,
                "version": str(getattr(torch, "__version__", "")),
                "compiled_cuda": str(getattr(getattr(torch, "version", None), "cuda", "")),
                "cuda_available": bool(torch.cuda.is_available()),
                "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            }
        except Exception as exc:  # pragma: no cover - depends on local driver state
            torch_info = {
                "installed": True,
                "cuda_available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    nvcc_matches = nvcc_release.startswith(SUPPORTED_CUDA_MAJOR_MINOR)
    torch_compiled = str(torch_info.get("compiled_cuda", ""))
    torch_matches = torch_compiled.startswith(SUPPORTED_CUDA_MAJOR_MINOR)
    return {
        "target_cuda": SUPPORTED_CUDA_MAJOR_MINOR,
        "nvcc": nvcc,
        "nvcc_release": nvcc_release,
        "nvcc_matches_target": nvcc_matches,
        "nvidia_smi": nvidia_smi,
        "driver_cuda": driver_cuda,
        "torch": torch_info,
        "torch_matches_target": torch_matches,
        "gpu_ready": bool(torch_info.get("installed") and torch_info.get("cuda_available")),
    }


def dependency_report() -> dict[str, Any]:
    """Return a structured dependency report for diagnostics."""
    statuses = [
        DependencyStatus("PyYAML", "yaml", _has_module("yaml"), True, "settings files"),
        DependencyStatus("requests", "requests", _has_module("requests"), True, "local model HTTP calls"),
        DependencyStatus("Pillow", "PIL", _has_module("PIL"), True, "image loading"),
        DependencyStatus("PyQt6", "PyQt6", _has_module("PyQt6"), True, "mission console UI"),
    ]

    missing_live = [item.name for item in statuses if item.required_for_live and not item.installed]
    py = python_status()
    if not py["ok"]:
        missing_live.append(f"Python {py['expected']} environment")

    return {
        "platform": platform.platform(),
        "python": py,
        "modules": [
            {
                "name": item.name,
                "import": item.import_name,
                "installed": item.installed,
                "required_for_live": item.required_for_live,
                "purpose": item.purpose,
            }
            for item in statuses
        ],
        "live_ready": not missing_live,
        "missing_live": missing_live,
        "cuda": cuda_report(),
    }


def live_runtime_blockers() -> list[str]:
    """Return human-readable blockers for real, non-simulation execution."""
    report = dependency_report()
    missing = [str(item) for item in report.get("missing_live", [])]
    if not missing:
        return []
    install = "scripts\\setup_py311_cuda128.bat"
    return [
        "Live execution is blocked because the local Python 3.11 environment is incomplete: "
        + ", ".join(missing)
        + f". Run `{install}` from the project root, then restart the agent."
    ]
