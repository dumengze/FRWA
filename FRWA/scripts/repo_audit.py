"""Repository hygiene checks for FRWA (Fruit-tree Reconstruction Workflow Agent).

The script is intentionally lightweight so it can run on a clean Windows
workstation before packaging or deployment. It checks the English product
surface and compiles Python modules without requiring Nerfstudio or GPU hardware.
"""

from __future__ import annotations

import argparse
import ast
import compileall
import sys
from pathlib import Path

CHECKED_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".bat", ".txt"}
IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache", "runs", "docs", "task", "figures"}
RESERVED_QOBJECT_METHOD_NAMES = {
    "event",
    "eventFilter",
    "childEvent",
    "customEvent",
    "timerEvent",
    "connectNotify",
    "disconnectNotify",
}


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def iter_checked_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in CHECKED_SUFFIXES:
            continue
        if any(part in IGNORED_PARTS for part in path.parts):
            continue
        yield path


def check_english_surface(root: Path) -> list[str]:
    issues: list[str] = []
    for path in iter_checked_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if has_cjk(text):
            rel = path.relative_to(root)
            for idx, line in enumerate(text.splitlines(), start=1):
                if has_cjk(line):
                    issues.append(f"{rel}:{idx}: contains non-English CJK text")
                    break
    return issues



def check_qt_signal_names(root: Path) -> list[str]:
    issues: list[str] = []
    for path in (root / "src").rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            issues.append(f"{path.relative_to(root)}:{exc.lineno}: syntax error before signal audit")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for stmt in node.body:
                if not isinstance(stmt, ast.Assign):
                    continue
                call = stmt.value
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                is_signal = (
                    isinstance(func, ast.Name)
                    and func.id == "pyqtSignal"
                    or isinstance(func, ast.Attribute)
                    and func.attr == "pyqtSignal"
                )
                if not is_signal:
                    continue
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id in RESERVED_QOBJECT_METHOD_NAMES:
                        issues.append(
                            f"{path.relative_to(root)}:{node.name}.{target.id} shadows QObject.{target.id}"
                        )
    return issues

def compile_python(root: Path) -> list[str]:
    ok = compileall.compile_dir(str(root / "src"), quiet=1)
    ok = compileall.compile_dir(str(root / "scripts"), quiet=1) and ok
    return [] if ok else ["Python compilation failed for src/ or scripts/."]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run repository packaging checks.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    issues = check_english_surface(root) + check_qt_signal_names(root) + compile_python(root)
    if issues:
        print("Repository audit failed:")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print("Repository audit passed: English product surface, Qt signal names, and Python compilation are clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
