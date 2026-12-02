"""Operator skip / confirm inputs for every catalog step.

Skip is catalog-driven: each step declares ``skip_param``. The runtime never
parses step keys such as ``stage1.`` to decide what to collect.

Skip rules
- Continue runs the step.
- Skip is allowed only when the step's result is supplied (or the step has no
  result file, such as environment check / viewer).
- Settings.yaml paths are prefills. They do not confirm a step.

Path formats for operator handoffs
- ``global_map_path``: robot mapping result as an existing ``.ply`` or ``.pcd`` file.
- ``nerfstudio_input_path``: UAV capture as a folder of many ``.png`` frames
  (for example ``frame_00001.png``, ``frame_00002.png``, ...).
- ``nerfstudio_output_dir``: COLMAP / ``ns-process-data`` output directory containing
  ``transforms.json``, aligned image folders (``images``, ``images_2``, ``images_4``,
  ``images_8``), ``colmap/`` params, and typically ``sparse_pc.ply``.
- ``segmented_ply_path``: target-tree segmentation result as an existing ``.ply`` file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.models import StepContract

CONFIRMED_PATHS_KEY = "confirmed_operator_paths"
SKIPPED_STEPS_KEY = "skipped_steps"

OPERATOR_RESULT_TARGETS = (
    "global_map_path",
    "nerfstudio_input_path",
    "nerfstudio_output_dir",
    "nerfstudio_export_config_path",
    "ply_path",
    "segmented_ply_path",
)

_PNG_SUFFIXES = {".png"}
_ROBOT_MAP_SUFFIXES = {".ply", ".pcd"}
_ALIGNED_IMAGE_DIRS = ("images", "images_2", "images_4", "images_8")


def skip_param_for(step: StepContract) -> str:
    return str(step.skip_param or step.target_key or "").strip()


def gate_needed(step: StepContract, params: dict[str, Any]) -> bool:
    if not getattr(step, "skippable", True):
        return False
    target = skip_param_for(step)
    if step.action == "wait_for_manual_path" and target and is_ready(params, target):
        return False
    return True


def initialize_operator_inputs(params: dict[str, Any]) -> dict[str, Any]:
    initialized = dict(params)
    confirmed = initialized.get(CONFIRMED_PATHS_KEY)
    if not isinstance(confirmed, dict):
        initialized[CONFIRMED_PATHS_KEY] = {}
    else:
        initialized[CONFIRMED_PATHS_KEY] = {
            str(name): bool(flag) for name, flag in confirmed.items() if str(name).strip()
        }
    skipped = initialized.get(SKIPPED_STEPS_KEY)
    if not isinstance(skipped, list):
        initialized[SKIPPED_STEPS_KEY] = []
    else:
        initialized[SKIPPED_STEPS_KEY] = [str(item) for item in skipped if str(item).strip()]
    return initialized


def candidate_path(params: dict[str, Any], target: str) -> str:
    return str(params.get(target) or "").strip()


def path_exists(path: str) -> bool:
    text = str(path or "").strip()
    return bool(text) and Path(text).expanduser().exists()


def _count_pngs(directory: Path) -> int:
    """Count PNG frames under a UAV capture folder (top-level first, then nested)."""
    count = 0
    try:
        for item in directory.iterdir():
            if item.is_file() and item.suffix.lower() in _PNG_SUFFIXES:
                count += 1
        if count:
            return count
        for item in directory.rglob("*"):
            if item.is_file() and item.suffix.lower() in _PNG_SUFFIXES:
                count += 1
    except OSError:
        return 0
    return count


def _has_aligned_image_folder(directory: Path) -> bool:
    for name in _ALIGNED_IMAGE_DIRS:
        folder = directory / name
        if folder.is_dir() and _count_pngs(folder) >= 1:
            return True
    return False


def _validate_processed_colmap_dir(resolved: Path) -> tuple[bool, str]:
    """Validate ns-process-data / COLMAP alignment output layout."""
    if not resolved.is_dir():
        return False, (
            "COLMAP alignment output must be a processed directory "
            "(transforms.json, images/, colmap/, …)."
        )
    if not (resolved / "transforms.json").is_file():
        return False, "Processed directory must contain transforms.json."
    if not _has_aligned_image_folder(resolved):
        return False, (
            "Processed directory must contain aligned PNG folders "
            "(images, images_2, images_4, and/or images_8)."
        )
    if not (resolved / "colmap").is_dir():
        return False, "Processed directory must contain a colmap/ folder (COLMAP params and sparse model)."
    return True, ""


def validate_result_path(target: str, path: str) -> tuple[bool, str]:
    """Return (ok, error_message) for operator/skip result paths by parameter name."""
    text = str(path or "").strip()
    if not text:
        return False, f"A path is required for `{target}`."
    resolved = Path(text).expanduser()
    if not resolved.exists():
        return False, f"The path does not exist: {resolved}"

    if target == "global_map_path":
        if not resolved.is_file() or resolved.suffix.lower() not in _ROBOT_MAP_SUFFIXES:
            return False, "Robot mapping output must be an existing .ply or .pcd point-cloud file."
        return True, ""

    if target == "nerfstudio_input_path":
        if not resolved.is_dir():
            return False, (
                "UAV capture output must be a folder of PNG images "
                "(typically many sequential frames such as frame_00001.png)."
            )
        png_count = _count_pngs(resolved)
        if png_count < 1:
            return False, (
                "UAV capture folder must contain PNG images "
                "(typically hundreds of sequential frames such as frame_00001.png)."
            )
        return True, ""

    if target == "nerfstudio_output_dir":
        return _validate_processed_colmap_dir(resolved)

    if target == "nerfstudio_export_config_path":
        if not resolved.is_file() or resolved.name.lower() != "config.yml":
            return False, "Training skip path must be an existing config.yml file."
        return True, ""

    if target == "ply_path":
        if not resolved.is_file() or resolved.suffix.lower() != ".ply":
            return False, "Point-cloud result must be an existing .ply file."
        return True, ""

    if target == "segmented_ply_path":
        if not resolved.is_file() or resolved.suffix.lower() != ".ply":
            return False, "Segmentation output must be an existing .ply point-cloud file."
        return True, ""

    return True, ""


def is_confirmed(params: dict[str, Any], target: str) -> bool:
    confirmed = params.get(CONFIRMED_PATHS_KEY) or {}
    if isinstance(confirmed, dict):
        return bool(confirmed.get(target))
    if isinstance(confirmed, (list, tuple, set)):
        return target in confirmed
    return False


def is_ready(params: dict[str, Any], target: str) -> bool:
    current = candidate_path(params, target)
    if not (is_confirmed(params, target) and path_exists(current)):
        return False
    ok, _ = validate_result_path(target, current)
    return ok


def confirm_updates(
    params: dict[str, Any],
    target: str,
    path: str,
    *,
    skipped: bool = False,
    step_key: str = "",
) -> dict[str, Any]:
    resolved = str(Path(path).expanduser())
    confirmed = dict(params.get(CONFIRMED_PATHS_KEY) or {})
    confirmed[target] = True
    updates: dict[str, Any] = {
        target: resolved,
        CONFIRMED_PATHS_KEY: confirmed,
    }
    if skipped:
        skipped_steps = [str(item) for item in (params.get(SKIPPED_STEPS_KEY) or [])]
        if step_key and step_key not in skipped_steps:
            skipped_steps.append(step_key)
        updates[SKIPPED_STEPS_KEY] = skipped_steps
    return updates


def skip_hints(step: StepContract) -> tuple[str, str]:
    target = skip_param_for(step)
    if step.key == "nerfstudio.process":
        continue_hint = (
            "Continue COLMAP pose estimation now. After feature extraction, matching and "
            "mapping can run for a long time with little new log output — that is normal."
        )
    else:
        continue_hint = f"Continue `{step.title}` now."
    if target:
        return (
            continue_hint,
            f"Skip this step and submit an existing `{target}` result path now.",
        )
    return (
        continue_hint,
        "Skip this step. Later steps must already have the artifacts they need.",
    )


def skip_evidence(step: StepContract, params: dict[str, Any], path: str, history: tuple[Any, ...] = ()) -> dict[str, Any]:
    """Build verifier-facing evidence from the skip result, using the step contract only."""
    target = skip_param_for(step)
    evidence: dict[str, Any] = {
        "operator_skipped": True,
        "step_key": step.key,
        "verification": step.verification,
        "action": step.action,
    }
    if target:
        updates = confirm_updates(params, target, path, skipped=True, step_key=step.key)
        resolved = str(updates[target])
        evidence["parameter_updates"] = updates
        evidence["input_path"] = resolved
        if step.verification == "training_config_created":
            evidence["config_path"] = resolved
        elif step.verification in {"pointcloud_created", "final_result_valid"}:
            evidence["ply_path"] = resolved
            if target == "segmented_ply_path":
                evidence["segmented_ply_path"] = resolved
        elif step.verification == "poses_sufficient":
            evidence["processed_dir"] = resolved
        if step.verification == "stage_prompt_ready":
            evidence["stage_prompt_ready"] = True
        return evidence

    if step.verification == "stage_prompt_ready":
        evidence["stage_prompt_ready"] = True
    if step.verification == "viewer_opened":
        url = str(params.get("viewer_url") or "")
        for record in reversed(tuple(history)):
            receipt = getattr(record, "receipt", None)
            found = str((receipt.evidence.get("viewer_url") if receipt else "") or "")
            if found:
                url = found
                break
        evidence["viewer_url"] = url
        evidence["viewer_skipped"] = True
        evidence["viewer_requested"] = True
    return evidence
