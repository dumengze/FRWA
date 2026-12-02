from __future__ import annotations

import importlib.metadata as md
import os
import site
import subprocess
import sys

PROJECT_PACKAGES = {
    "PyQt6",
    "PyQt6-Qt6",
    "PyQt6-sip",
    "Pillow",
    "PyYAML",
    "requests",
    "pytest",
    "typing_extensions",
    "typing-extensions",
    "pywin32",
}
COMMON_CONTAMINATION = [
    "chromadb",
    "fastapi",
    "langchain",
    "langchain-community",
    "langchain-classic",
    "kubernetes",
    "opentelemetry-api",
    "posthog",
]


def _dist_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return ""


def main() -> int:
    print("Python executable:", sys.executable)
    print("Python version:", sys.version.replace("\n", " "))
    print("CONDA_DEFAULT_ENV:", os.environ.get("CONDA_DEFAULT_ENV", ""))
    print("PYTHONNOUSERSITE:", os.environ.get("PYTHONNOUSERSITE", ""))
    print("User site enabled:", site.ENABLE_USER_SITE)
    try:
        print("User site path:", site.getusersitepackages())
    except Exception as exc:
        print("User site path: unavailable", exc)
    print()

    contaminated = []
    for name in COMMON_CONTAMINATION:
        version = _dist_version(name)
        if version:
            contaminated.append((name, version))
    if contaminated:
        print("Unexpected packages visible in this environment:")
        for name, version in contaminated:
            print(f"  - {name} {version}")
        print(
            "These packages are not required by this agent and usually mean "
            "the env is reused/polluted or user-site packages are leaking."
        )
    else:
        print("No common contamination packages detected.")
    print()

    print("pip check:")
    result = subprocess.run([sys.executable, "-m", "pip", "check"], text=True, capture_output=True)
    output = (result.stdout + result.stderr).strip()
    print(output or "No broken requirements found.")
    print()

    project_missing = []
    for name in sorted(PROJECT_PACKAGES):
        if name in {"typing_extensions"}:
            continue
        if not _dist_version(name):
            project_missing.append(name)
    if project_missing:
        print("Project packages missing:", ", ".join(project_missing))
    else:
        print("Project package set appears installed.")

    return 1 if result.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
