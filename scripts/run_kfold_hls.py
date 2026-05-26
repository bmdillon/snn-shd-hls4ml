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
    qat_dir_root = Path(cfg["source_qat_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out_dir / "config.yaml")

    qat_stage_cfg = load_yaml(qat_dir_root / "config.yaml")
    fp32_stage_cfg = load_yaml(Path(qat_stage_cfg["source_fp32_dir"]) / "config.yaml")
    pre_stage_cfg = load_yaml(Path(fp32_stage_cfg["source_preprocess_dir"]) / "config.yaml")
    k_folds = int(cfg.get("k_folds", qat_stage_cfg.get("k_folds", fp32_stage_cfg.get("k_folds", pre_stage_cfg["k_folds"]))))
    precision = str(qat_stage_cfg["precision"])
    hls_base = load_yaml(cfg["base_configs"]["hls"])
    result_paths = []

    for fold in range(k_folds):
        fold_dir = out_dir / fold_name(fold)
        config_dir = fold_dir / "configs"
        hls_dir = fold_dir / "hls"
        qat_fold = qat_dir_root / fold_name(fold)
        fp32_dir = Path(qat_stage_cfg["source_fp32_dir"])
        fp32_stage_cfg = load_yaml(fp32_dir / "config.yaml")
        pre_fold = Path(fp32_stage_cfg["source_preprocess_dir"]) / fold_name(fold)

        run_id = f"{cfg['run_id']}_{fold_name(fold)}"
        hls_cfg = deep_update(hls_base, cfg.get("hls_overrides"))
        hls_cfg["run_id"] = run_id
        hls_cfg["inputs"] = {
            "preprocess_result": str(pre_fold / "result.yaml"),
            "source_training_result": str(qat_fold / "qat" / "result.yaml"),
            "model_checkpoint": str(qat_fold / "qat" / "materialized.pt"),
            "reference_predictions_npz": str(qat_fold / "qat" / "test_predictions.npz"),
            "reference_prediction_key": "pred_materialized_fake_quant",
        }
        hls_cfg["precision"]["default"] = precision_to_type(precision)
        hls_cfg["hls"]["output_dir"] = str(hls_dir / "project")
        hls_cfg["outputs"] = {
            "result_yaml": str(hls_dir / "result.yaml"),
            "log_file": str(hls_dir / "run.log"),
            "predictions_npz": str(hls_dir / "predictions.npz"),
        }
        hls_config_path = config_dir / "hls_csim.yaml"
        save_yaml(hls_cfg, hls_config_path)
        if result_succeeded(hls_cfg["outputs"]["result_yaml"]) and not args.force:
            print(f"[skip-success] {hls_cfg['outputs']['result_yaml']}")
        else:
            cmd = [sys.executable, "scripts/run_hls.py", "--config", str(hls_config_path), "--no-rtl-cosim"]
            print("[run] " + " ".join(cmd))
            subprocess.run(cmd, check=True)
        result_paths.append(hls_cfg["outputs"]["result_yaml"])

    summarize_metric(
        result_paths,
        {
            "val_accuracy": ["metrics", "val", "accuracy"],
            "test_accuracy": ["metrics", "test", "accuracy"],
            "test_reference_agreement": ["metrics", "test", "hls_vs_reference_agreement"],
            "debug_prediction_agreement": ["checks", "debug_prediction_agreement"],
        },
        out_dir / "summary.yaml",
    )


if __name__ == "__main__":
    main()
