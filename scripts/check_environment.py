from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bootstrap import make_model
from src.config import load_settings
from src.runtime_checks import cuda_report, dependency_report, python_status


def _one_line(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text[:limit] + ("..." if len(text) > limit else "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep", action="store_true", help="also run a text-model inference probe")
    parser.add_argument("--strict-python", action="store_true", help="fail unless the current interpreter is Python 3.11.x")
    parser.add_argument("--gpu", action="store_true", help="also require a CUDA-visible PyTorch installation")
    args = parser.parse_args()

    print(f"Project: {ROOT}")
    report = dependency_report()
    py = report["python"]
    print(f"Platform: {report['platform']}")
    print(f"Python: {py['version']} ({py['executable']})")
    print(f"Python target: {py['expected']} -> {'OK' if py['ok'] else 'MISMATCH'}")
    for item in report["modules"]:
        marker = "OK" if item["installed"] else "MISSING"
        required = "required" if item["required_for_live"] else "optional"
        print(f"python {item['import']}: {marker} ({required}; {item['purpose']})")
    print(f"conda: {shutil.which('conda') or 'NOT FOUND'}")
    print(f"ollama CLI: {shutil.which('ollama') or 'NOT FOUND (API may still be running)'}")

    settings = load_settings(ROOT)
    cuda = cuda_report()
    nvcc = cuda["nvcc"]
    smi = cuda["nvidia_smi"]
    torch_info = cuda["torch"]
    print(f"CUDA target: {cuda['target_cuda']}")
    print(
        "nvcc: "
        + (f"OK release {cuda['nvcc_release']} ({nvcc['path']})" if nvcc["available"] else "NOT FOUND")
    )
    if nvcc["available"] and not cuda["nvcc_matches_target"]:
        print(f"nvcc warning: detected release {cuda['nvcc_release'] or 'unknown'}, target is {cuda['target_cuda']}")
    print(
        "nvidia-smi: "
        + (f"OK driver CUDA {cuda['driver_cuda'] or 'unknown'}" if smi["available"] else "NOT FOUND")
    )
    if torch_info.get("installed"):
        print(
            "torch: OK "
            + str(torch_info.get("version", ""))
            + f" compiled CUDA {torch_info.get('compiled_cuda', '')}; cuda_available={torch_info.get('cuda_available')}"
        )
        if torch_info.get("device_name"):
            print(f"torch device: {torch_info['device_name']}")
    else:
        print("torch: NOT INSTALLED (install requirements-gpu-cu128.txt if GPU verification is needed)")

    text = make_model(settings.get("models", {}).get("text_llm", {}))
    text_health = text.health()
    print(f"Ollama server: {'OK' if text_health.get('server_ok') else 'FAILED'} {text_health.get('version', '')}")
    print(f"text model {text.model}: {'OK' if text_health.get('model_installed') else 'MISSING'}")
    if text_health.get("error"):
        print("Ollama error:", _one_line(text_health["error"]))

    failed = list(report.get("missing_live", []))
    if args.strict_python and not python_status()["ok"]:
        failed.append("Python 3.11.x")
    if args.gpu:
        if not torch_info.get("installed"):
            failed.append("torch CUDA package")
        if not torch_info.get("cuda_available"):
            failed.append("torch.cuda.is_available()")
        if nvcc["available"] and cuda["nvcc_release"] and not cuda["nvcc_matches_target"]:
            failed.append(f"CUDA {cuda['target_cuda']} nvcc")
    if args.deep and text_health.get("model_installed"):
        try:
            reply = text.chat_json(
                "Return JSON only.",
                'Return {"ok": true}.',
                schema={
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            )
            print("text inference:", "OK" if reply.get("ok") else f"FAILED {reply}")
        except Exception as exc:
            print("text inference: FAILED", exc)
            failed.append("qwen3 inference")

    if not text_health.get("model_installed"):
        failed.append(text.model)
    if failed:
        unique_failed = []
        for item in failed:
            if item not in unique_failed:
                unique_failed.append(item)
        print("\nEnvironment is not ready:", ", ".join(str(item) for item in unique_failed))
        print("Fix command: scripts\\setup_py311_cuda128.bat")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
