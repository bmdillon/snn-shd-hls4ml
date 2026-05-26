#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_shd.config import load_yaml, resolve_config, save_yaml
from snn_shd.io_utils import load_checkpoint
from snn_shd.logging_utils import setup_logging
from snn_shd.models import build_model
from snn_shd.neurobench_utils import local_snn_activity, try_neurobench
from snn_shd.reproducibility import choose_device, collect_environment
from snn_shd.train import evaluate_torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = resolve_config(load_yaml(args.config), Path.cwd())
    device = choose_device(cfg.get("evaluation", {}).get("device", "auto"))
    setup_logging(cfg["outputs"]["log_file"])
    result = {"run": {"id": cfg["run_id"], "script": Path(__file__).name, "timestamp": datetime.now(timezone.utc).isoformat(), "status": "success", "hostname": socket.gethostname()}, "environment": collect_environment(device, Path.cwd()), "config_snapshot": cfg}
    try:
        pre = load_yaml(cfg["inputs"]["preprocess_result"])
        model_result = load_yaml(cfg["inputs"]["model_result"])
        cfg["model"] = model_result["model"]
        model = build_model(cfg).to(device)
        model.load_state_dict(load_checkpoint(cfg["inputs"]["model_checkpoint"], device)["model_state_dict"])
        art = pre["artifacts"]
        ds = cfg["evaluation"].get("dataset", "test")
        x = np.load(art[f"x_{ds}"])
        y = np.load(art[f"y_{ds}"])
        max_samples = cfg["evaluation"].get("max_samples")
        if max_samples is not None:
            x, y = x[: int(max_samples)], y[: int(max_samples)]
        batch_size = int(cfg["evaluation"].get("batch_size", 64))
        runtime = cfg.get("model_runtime", {})
        eval_metrics = evaluate_torch(model, x, y, qat=runtime.get("qat", False), precision=runtime.get("precision"), readout_membrane_precision=runtime.get("readout_membrane_precision"), batch_size=batch_size, device=device)
        local = local_snn_activity(
            model,
            x,
            batch_size=batch_size,
            device=device,
            qat=runtime.get("qat", False),
            precision=runtime.get("precision"),
        )
        nb = try_neurobench(
            model,
            x,
            y,
            device=device,
            batch_size=batch_size,
            qat=runtime.get("qat", False),
            precision=runtime.get("precision"),
            readout_membrane_precision=runtime.get("readout_membrane_precision"),
        )
        result.update({"inputs": cfg["inputs"], "metrics": {"evaluation": eval_metrics, "neurobench": nb, "local_snn_activity": local}, "artifacts": {"log_file": cfg["outputs"]["log_file"]}})
    except Exception as err:
        logging.exception("run_neurobench failed")
        result["run"]["status"] = "failed"
        result["error"] = {"type": type(err).__name__, "message": str(err)}
    save_yaml(result, cfg["outputs"]["result_yaml"])
    if result["run"]["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
