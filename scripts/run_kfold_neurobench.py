#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_shd.config import deep_update, load_yaml, save_yaml
from snn_shd.kfold import fold_name, mean_std, precision_to_type, result_succeeded


def numeric_leaves(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            out.update(numeric_leaves(value, child))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def source_paths(source_dir: Path, fold: int) -> dict[str, str]:
    cfg = load_yaml(source_dir / "config.yaml")
    k_folds = int(cfg.get("k_folds") or len(sorted(source_dir.glob("fold[0-9][0-9]"))))
    fold_dir = source_dir / fold_name(fold)
    if (fold_dir / "qat" / "result.yaml").exists() or cfg["run_id"].startswith("qat_"):
        fp32_cfg = load_yaml(Path(cfg["source_fp32_dir"]) / "config.yaml")
        pre_fold = Path(fp32_cfg["source_preprocess_dir"]) / fold_name(fold)
        return {
            "preprocess_result": str(pre_fold / "result.yaml"),
            "model_result": str(fold_dir / "qat" / "result.yaml"),
            "model_checkpoint": str(fold_dir / "qat" / "materialized.pt"),
            "precision": precision_to_type(str(cfg["precision"])),
            "k_folds": k_folds,
        }
    pre_fold = Path(cfg["source_preprocess_dir"]) / fold_name(fold)
    return {
        "preprocess_result": str(pre_fold / "result.yaml"),
        "model_result": str(fold_dir / "fp32" / "result.yaml"),
        "model_checkpoint": str(fold_dir / "fp32" / "best.pt"),
        "precision": None,
        "k_folds": k_folds,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    out_dir = Path(cfg["out_dir"])
    source_dir = Path(cfg["source_model_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out_dir / "config.yaml")

    first = source_paths(source_dir, 0)
    k_folds = int(cfg.get("k_folds", first["k_folds"]))
    result_paths = []
    for fold in range(k_folds):
        paths = source_paths(source_dir, fold)
        fold_dir = out_dir / fold_name(fold)
        nb_cfg = deep_update(
            {
                "run_id": f"{cfg['run_id']}_{fold_name(fold)}",
                "inputs": {
                    "preprocess_result": paths["preprocess_result"],
                    "model_result": paths["model_result"],
                    "model_checkpoint": paths["model_checkpoint"],
                },
                "evaluation": {
                    "dataset": "test",
                    "device": "auto",
                    "batch_size": 64,
                    "max_samples": None,
                },
                "model_runtime": {
                    "qat": paths["precision"] is not None,
                    "precision": paths["precision"],
                    "readout_membrane_precision": None,
                },
                "outputs": {
                    "result_yaml": str(fold_dir / "result.yaml"),
                    "log_file": str(fold_dir / "run.log"),
                },
            },
            cfg.get("neurobench_overrides"),
        )
        config_path = fold_dir / "config.yaml"
        save_yaml(nb_cfg, config_path)
        if result_succeeded(nb_cfg["outputs"]["result_yaml"]) and not args.force:
            print(f"[skip-success] {nb_cfg['outputs']['result_yaml']}")
        else:
            cmd = [sys.executable, "scripts/run_neurobench.py", "--config", str(config_path)]
            print("[run] " + " ".join(cmd))
            subprocess.run(cmd, check=True)
        result_paths.append(nb_cfg["outputs"]["result_yaml"])

    fold_rows = []
    collected: dict[str, list[float]] = {}
    for path in result_paths:
        path = Path(path)
        if not path.exists():
            fold_rows.append({"result": str(path), "status": "missing"})
            continue
        result = load_yaml(path)
        row = {"result": str(path), "status": result.get("run", {}).get("status")}
        if row["status"] == "success":
            leaves = numeric_leaves(result.get("metrics", {}))
            for name, value in leaves.items():
                row[name] = value
                collected.setdefault(name, []).append(value)
        fold_rows.append(row)

    save_yaml(
        {
            "source_model_dir": str(source_dir),
            "folds": fold_rows,
            "metrics": {name: mean_std(values) for name, values in sorted(collected.items())},
        },
        out_dir / "summary.yaml",
    )


if __name__ == "__main__":
    main()
