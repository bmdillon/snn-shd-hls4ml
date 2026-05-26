#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_shd.config import deep_update, load_yaml, save_yaml
from snn_shd.kfold import fold_name, precision_to_type, result_succeeded, summarize_metric


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    out_dir = Path(cfg["out_dir"])
    fp32_dir = Path(cfg["source_fp32_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out_dir / "config.yaml")

    fp32_cfg = load_yaml(fp32_dir / "config.yaml")
    pre_stage_cfg = load_yaml(Path(fp32_cfg["source_preprocess_dir"]) / "config.yaml")
    seed = int(cfg.get("seed", fp32_cfg.get("seed", pre_stage_cfg.get("seed", 0))))
    k_folds = int(cfg.get("k_folds", fp32_cfg.get("k_folds", pre_stage_cfg["k_folds"])))
    precision = str(cfg["precision"])
    qat_base = load_yaml(cfg["base_configs"]["qat"])
    result_paths = []

    for fold in range(k_folds):
        fold_dir = out_dir / fold_name(fold)
        config_dir = fold_dir / "configs"
        qat_dir = fold_dir / "qat"
        fp_fold = fp32_dir / fold_name(fold)
        fp_result = fp_fold / "fp32" / "result.yaml"
        fp_checkpoint = fp_fold / "fp32" / "best.pt"
        pre_root = Path(fp32_cfg["source_preprocess_dir"])
        pre_result = pre_root / fold_name(fold) / "result.yaml"

        run_id = f"{cfg['run_id']}_{fold_name(fold)}"
        qat_cfg = deep_update(qat_base, cfg.get("qat_overrides"))
        qat_cfg["run_id"] = run_id
        qat_cfg["inputs"] = {
            "preprocess_result": str(pre_result),
            "fp32_result": str(fp_result),
            "fp32_checkpoint": str(fp_checkpoint),
        }
        qat_cfg["quantization"]["precision"] = precision_to_type(precision)
        qat_cfg["training"]["seed"] = seed + fold
        qat_cfg["outputs"] = {
            "checkpoint_best_fake_quant": str(qat_dir / "best_fake_quant.pt"),
            "checkpoint_last_fake_quant": str(qat_dir / "last_fake_quant.pt"),
            "checkpoint_materialized": str(qat_dir / "materialized.pt"),
            "result_yaml": str(qat_dir / "result.yaml"),
            "log_file": str(qat_dir / "run.log"),
            "predictions_npz": str(qat_dir / "test_predictions.npz"),
        }
        qat_config_path = config_dir / "qat.yaml"
        save_yaml(qat_cfg, qat_config_path)
        if result_succeeded(qat_cfg["outputs"]["result_yaml"]) and not args.force:
            print(f"[skip-success] {qat_cfg['outputs']['result_yaml']}")
        else:
            cmd = [sys.executable, "scripts/train_qat.py", "--config", str(qat_config_path)]
            print("[run] " + " ".join(cmd))
            subprocess.run(cmd, check=True)
        result_paths.append(qat_cfg["outputs"]["result_yaml"])

    summarize_metric(
        result_paths,
        {
            "val_accuracy": ["metrics", "materialized_fake_quant_path", "val", "accuracy"],
            "test_accuracy": ["metrics", "materialized_fake_quant_path", "test_accuracy"],
            "fp32_vs_fake_quant_test": ["metrics", "agreements", "fp32_vs_fake_quant_test"],
            "pre_vs_materialized_test": ["metrics", "agreements", "fake_quant_pre_vs_materialized_fake_quant_test"],
        },
        out_dir / "summary.yaml",
    )


if __name__ == "__main__":
    main()
