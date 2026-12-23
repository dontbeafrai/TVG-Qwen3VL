"""YAML configuration management with hardware profile overrides and CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a deep copy of `base`."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return a dict."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping in {cfg_path}")
    return data


def load_config(
    path: str | Path,
    profile: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load config YAML, optionally applying a named profile (`local`/`cloud`) and overrides."""
    raw = load_yaml(path)
    profiles = raw.get("profiles", {})
    cfg = {k: copy.deepcopy(v) for k, v in raw.items() if k != "profiles"}

    if profile is not None:
        if profile not in profiles:
            available = ", ".join(sorted(profiles.keys())) or "none"
            raise ValueError(f"Unknown profile '{profile}' in {path}. Available: {available}")
        cfg = deep_merge(cfg, profiles[profile])
        cfg["_profile"] = profile
    else:
        cfg["_profile"] = "default"

    if overrides:
        cfg = deep_merge(cfg, overrides)

    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Save effective configuration snapshot to YAML for experiment reproducibility."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out_path
