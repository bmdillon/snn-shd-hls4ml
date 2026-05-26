from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(obj: dict[str, Any], path: str | Path) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(to_builtin(obj), f, sort_keys=False)


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _expand(value: Any, project_root: Path | None) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v, project_root) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, project_root) for v in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(os.path.expanduser(value))
        if project_root is not None and ("/" in expanded or expanded.startswith(".")):
            p = Path(expanded)
            if not p.is_absolute():
                return str((project_root / p).resolve())
        return expanded
    return value


def resolve_config(config: dict[str, Any], project_root: Path | None = None) -> dict[str, Any]:
    return _expand(copy.deepcopy(config), project_root)


def deep_update(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    """Return a recursive merge without mutating either input."""
    out = copy.deepcopy(base)
    if not override:
        return out
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def require_keys(config: dict[str, Any], keys: list[str]) -> None:
    missing = []
    for key in keys:
        cur: Any = config
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                missing.append(key)
                break
            cur = cur[part]
    if missing:
        raise KeyError(f"Missing required config keys: {', '.join(missing)}")


def channel_ids_from_config(cfg: dict[str, Any]) -> list[int]:
    if isinstance(cfg, list):
        return [int(x) for x in cfg]
    if cfg.get("type") == "range":
        return list(range(int(cfg["start"]), int(cfg["stop"]), int(cfg["step"])))
    raise ValueError(f"Unsupported channel_ids config: {cfg!r}")


def timesteps_from_preprocessing_config(cfg: dict[str, Any]) -> int:
    if "bin_width_ms" in cfg:
        duration_ms = float(cfg["sample_duration_s"]) * 1000.0
        timesteps = int(round(duration_ms / float(cfg["bin_width_ms"])))
        if timesteps <= 0:
            raise ValueError("preprocessing.bin_width_ms produced a non-positive timestep count.")
        return timesteps
    return int(cfg["timesteps"])
