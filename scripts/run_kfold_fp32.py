#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_shd.config import deep_update, load_yaml, save_yaml
from snn_shd.kfold import fold_name, result_succeeded, summarize_metric


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out_dir / "config.yaml")

    hidden = int(cfg["hidden"])
    pre_dir = Path(cfg["source_preprocess_dir"])
    pre_stage_cfg = load_yaml(pre_dir / "config.yaml")
    seed = int(cfg.get("seed", pre_stage_cfg.get("seed", 0)))
    k_folds = int(cfg.get("k_folds", pre_stage_cfg["k_folds"]))
    fp_base = load_yaml(cfg["base_configs"]["fp32"])
    result_paths = []

    for fold in range(k_folds):
        fold_dir = out_dir / fold_name(fold)
        config_dir = fold_dir / "configs"
        fp_dir = fold_dir / "fp32"
        pre_result = pre_dir / fold_name(fold) / "result.yaml"

        fp_run_id = f"{cfg['run_id']}_{fold_name(fold)}"
        fp_cfg = deep_update(fp_base, cfg.get("fp32_overrides"))
        fp_cfg["run_id"] = fp_run_id
        fp_cfg["inputs"] = {"preprocess_result": str(pre_result)}
        fp_cfg["model"]["hidden"] = hidden
        fp_cfg["training"]["seed"] = seed + fold
        fp_cfg["outputs"] = {
            "checkpoint_best": str(fp_dir / "best.pt"),
            "checkpoint_last": str(fp_dir / "last.pt"),
            "result_yaml": str(fp_dir / "result.yaml"),
            "log_file": str(fp_dir / "run.log"),
            "predictions_npz": str(fp_dir / "test_predictions.npz"),
        }
        fp_config_path = config_dir / "fp32.yaml"
        save_yaml(fp_cfg, fp_config_path)
        if result_succeeded(fp_cfg["outputs"]["result_yaml"]) and not args.force:
            print(f"[skip-success] {fp_cfg['outputs']['result_yaml']}")
        else:
            cmd = [sys.executable, "scripts/train_fp32.py", "--config", str(fp_config_path)]
            print("[run] " + " ".join(cmd))
            subprocess.run(cmd, check=True)
        result_paths.append(fp_cfg["outputs"]["result_yaml"])

    summarize_metric(
        result_paths,
        {
            "train_accuracy": ["metrics", "train", "accuracy"],
            "val_accuracy": ["metrics", "val", "accuracy"],
            "test_accuracy": ["metrics", "test", "accuracy"],
        },
        out_dir / "summary.yaml",
    )


if __name__ == "__main__":
    main()
