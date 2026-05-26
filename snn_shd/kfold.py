from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .config import load_yaml, save_yaml


def fold_name(fold: int) -> str:
    return f"fold{fold:02d}"


def precision_to_type(token: str) -> str:
    width, integer = token.split("_", 1)
    return f"ap_fixed<{int(width)},{int(integer)},AP_RND_CONV,AP_SAT>"


def result_succeeded(path: str | Path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        return load_yaml(path).get("run", {}).get("status") == "success"
    except Exception:
        return False


def mean_std(values: list[float]) -> dict[str, float | int | None]:
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "std": None}
    mean = sum(values) / len(values)
    if len(values) == 1:
        std = 0.0
    else:
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    return {"n": len(values), "mean": mean, "std": std}


def nested_get(obj: dict[str, Any], path: list[str], default=None):
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def summarize_metric(result_paths: list[str | Path], metric_paths: dict[str, list[str]], out_path: str | Path) -> dict[str, Any]:
    rows = []
    collected = {name: [] for name in metric_paths}
    for path in result_paths:
        path = Path(path)
        if not path.exists():
            rows.append({"result": str(path), "status": "missing"})
            continue
        result = load_yaml(path)
        status = result.get("run", {}).get("status")
        row: dict[str, Any] = {"result": str(path), "status": status}
        if status == "success":
            for name, metric_path in metric_paths.items():
                value = nested_get(result, metric_path)
                row[name] = value
                if value is not None:
                    collected[name].append(float(value))
        rows.append(row)
    summary = {
        "folds": rows,
        "metrics": {name: mean_std(values) for name, values in collected.items()},
    }
    save_yaml(summary, out_path)
    return summary
