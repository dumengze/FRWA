"""Configuration loading with an explicit user-local overlay.

The shipped ``settings.yaml`` defines the product defaults. Changes made from the
GUI are written to ``settings.local.yaml`` and merged at startup, so upgrades do
not overwrite machine-specific paths or model choices.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def load_settings(project_root: Path) -> dict[str, Any]:
    config_dir = project_root / "config"
    default_path = config_dir / "settings.yaml"
    if not default_path.exists():
        raise FileNotFoundError(f"Missing settings file: {default_path}")
    base = yaml.safe_load(default_path.read_text(encoding="utf-8")) or {}
    local_path = config_dir / "settings.local.yaml"
    if local_path.exists():
        local = yaml.safe_load(local_path.read_text(encoding="utf-8")) or {}
        if not isinstance(local, dict):
            raise ValueError(f"Invalid local settings: {local_path}")
        base = _deep_merge(base, local)
    if not isinstance(base, dict):
        raise ValueError(f"Invalid settings: {default_path}")
    return _expand(base)


def save_local_settings(project_root: Path, values: dict[str, Any]) -> Path:
    path = project_root / "config" / "settings.local.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(values, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _non_empty_mapping(values: dict[str, Any] | None) -> dict[str, Any]:
    """Return only values that are semantically present.

    Local LLMs sometimes include canonical parameter names with empty strings
    because the field exists in the schema. Empty model proposals must not wipe
    application defaults or operator-entered UI values; otherwise a valid plan
    is blocked even though the dashboard has the inputs.
    """
    cleaned: dict[str, Any] = {}
    for key, value in (values or {}).items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        cleaned[key] = value
    return cleaned


def merge_parameters(
    settings: dict[str, Any],
    user_params: dict[str, Any],
    llm_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    defaults = _non_empty_mapping(dict(settings.get("workflow", {}).get("defaults", {})))
    llm_values = _non_empty_mapping(llm_overrides)
    user_values = _non_empty_mapping(user_params)
    merged = {**defaults, **llm_values, **user_values}
    nerfstudio = settings.get("nerfstudio", {}) if isinstance(settings.get("nerfstudio", {}), dict) else {}
    merged.setdefault("conda_env", nerfstudio.get("conda_env", "nerfstudio"))
    merged.setdefault("nerfstudio_workdir", nerfstudio.get("workdir", ""))
    return merged
