#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_shd.config import deep_update, load_yaml, save_yaml
from snn_shd.kfold import fold_name, result_succeeded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out_dir / "config.yaml")

    seed = int(cfg.get("seed", 0))
    k_folds = int(cfg["k_folds"])
    pre_base = load_yaml(cfg["base_configs"]["preprocess"])
    result_paths = []

    for fold in range(k_folds):
        fold_dir = out_dir / fold_name(fold)
        pre_cfg = deep_update(pre_base, cfg.get("preprocess_overrides"))
        pre_cfg["run_id"] = f"{cfg['run_id']}_{fold_name(fold)}"
        pre_cfg["split"] = deep_update(
            pre_cfg.get("split", {}),
            {"seed": seed, "mode": "kfold", "n_folds": k_folds, "fold_index": fold},
        )
        pre_cfg["outputs"] = {
            "result_dir": str(fold_dir / "data"),
            "result_yaml": str(fold_dir / "result.yaml"),
            "log_file": str(fold_dir / "run.log"),
        }
        config_path = fold_dir / "config.yaml"
        save_yaml(pre_cfg, config_path)
        if result_succeeded(pre_cfg["outputs"]["result_yaml"]) and not args.force:
            print(f"[skip-success] {pre_cfg['outputs']['result_yaml']}")
        else:
            cmd = [sys.executable, "scripts/preprocess_data.py", "--config", str(config_path)]
            print("[run] " + " ".join(cmd))
            subprocess.run(cmd, check=True)
        result_paths.append(pre_cfg["outputs"]["result_yaml"])

    save_yaml({"fold_results": result_paths}, out_dir / "summary.yaml")


if __name__ == "__main__":
    main()
