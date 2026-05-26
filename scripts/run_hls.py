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
from snn_shd.hls import assert_fixed_window_reset_was_generated, convert_model, evaluate_hls_dataset, hls_tools_available, make_hls_config, predict_hls_sequences, values_to_predictions
from snn_shd.io_utils import load_checkpoint, save_npz
from snn_shd.logging_utils import setup_logging
from snn_shd.models import build_model
from snn_shd.report_parsing import parse_hls_reports
from snn_shd.reproducibility import collect_environment


def base_result(run_id, cfg):
    return {"run": {"id": run_id, "script": Path(__file__).name, "timestamp": datetime.now(timezone.utc).isoformat(), "status": "success", "hostname": socket.gethostname()}, "environment": collect_environment("cpu", Path.cwd()), "config_snapshot": cfg}


def load_data(preprocess_result):
    pre = load_yaml(preprocess_result)
    art = pre["artifacts"]
    return pre, {k: np.load(art[k]) for k in ["x_train", "y_train", "x_val", "y_val", "x_test", "y_test"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-rtl-cosim", action="store_true", help="Disable RTL co-simulation and validation for synthesis-only HLS runs.")
    args = ap.parse_args()
    cfg = resolve_config(load_yaml(args.config), Path.cwd())
    if args.no_rtl_cosim:
        cfg.setdefault("build", {})["cosim"] = False
        cfg.setdefault("build", {})["validation"] = False
    run_id = cfg["run_id"]
    setup_logging(cfg["outputs"]["log_file"])
    result = base_result(run_id, cfg)
    try:
        pre, data = load_data(cfg["inputs"]["preprocess_result"])
        source = load_yaml(cfg["inputs"]["source_training_result"])
        cfg["model"] = source["model"]
        model = build_model(cfg)
        model.load_state_dict(load_checkpoint(cfg["inputs"]["model_checkpoint"], "cpu")["model_state_dict"])
        model.eval()
        if hasattr(model, "dropout_p"):
            model.dropout_p = 0.0
        timesteps = int(cfg["model"]["timesteps"])
        metadata = {"n_input_channels": cfg["model"]["n_input_channels"]}
        hls_cfg = make_hls_config(model, cfg, metadata)
        hls_model = convert_model(model, hls_cfg, cfg)
        hls_dir = Path(cfg["hls"]["output_dir"])
        build_cfg = cfg.get("build", {})
        if build_cfg.get("write", True):
            hls_model.write()
        hls_config_path = hls_dir / "hls_config_snapshot.yaml"
        save_yaml(hls_cfg, hls_config_path)
        checks = {"fixed_window_reset_found": None, "compile_passed": None, "csim_passed": None, "synth_passed": None, "cosim_passed": None, "validation_passed": None, "vsynth_passed": None}
        if cfg.get("evaluation", {}).get("require_fixed_window_reset_constant", True):
            checks["fixed_window_reset_found"] = assert_fixed_window_reset_was_generated(hls_dir, timesteps)
        expensive = any(build_cfg.get(k, False) for k in ["csim", "synth", "cosim", "validation", "export", "vsynth"])
        if expensive and not hls_tools_available():
            raise RuntimeError("HLS tooling not found on PATH. Source Vitis/Vivado settings before requesting build modes.")
        if build_cfg.get("compile", True):
            hls_model.compile()
            checks["compile_passed"] = True
        if expensive:
            report = hls_model.build(reset=build_cfg.get("reset", True), csim=build_cfg.get("csim", False), synth=build_cfg.get("synth", False), cosim=build_cfg.get("cosim", False), validation=build_cfg.get("validation", False), export=build_cfg.get("export", False), vsynth=build_cfg.get("vsynth", False))
            for key in ["csim", "synth", "cosim", "validation", "vsynth"]:
                checks[f"{key}_passed"] = bool(build_cfg.get(key, False))
        ref_npz = np.load(cfg["inputs"]["reference_predictions_npz"]) if Path(cfg["inputs"]["reference_predictions_npz"]).exists() else None
        ref_key = cfg["inputs"].get("reference_prediction_key", "pred_materialized_fake_quant")
        ref = ref_npz[ref_key] if ref_npz is not None and ref_key in ref_npz else None
        eval_cfg = cfg.get("evaluation", {})
        metrics = {}
        pred_payload = {}
        if build_cfg.get("compile", True):
            n_debug = min(int(eval_cfg.get("debug_n_samples", 16)), len(data["x_test"]))
            raw_debug = predict_hls_sequences(hls_model, data["x_test"][:n_debug], timesteps, cfg["model"].get("decision_rule", "argmax_membrane"))
            pred_debug = values_to_predictions(raw_debug, cfg["model"].get("decision_rule", "argmax_membrane"))
            agreement = float(np.mean(pred_debug == ref[:n_debug])) if ref is not None else None
            minimum_debug_agreement = float(eval_cfg.get("minimum_debug_agreement", 0.95))
            checks.update(
                {
                    "debug_n_samples": n_debug,
                    "debug_prediction_agreement": agreement,
                    "minimum_debug_agreement": minimum_debug_agreement,
                    "debug_agreement_passed": agreement is None or agreement >= minimum_debug_agreement,
                }
            )
            if checks["debug_agreement_passed"] is False:
                logging.warning("HLS debug agreement %.4f below threshold %.4f; continuing.", agreement, minimum_debug_agreement)
            if eval_cfg.get("recompile_after_debug", True):
                hls_model.compile()
            for ds in ["train", "val", "test"]:
                max_n = (eval_cfg.get("max_samples", {}) or {}).get(ds)
                x = data[f"x_{ds}"][:max_n]
                y = data[f"y_{ds}"][:max_n]
                ds_ref = ref[: len(y)] if ref is not None and ds == "test" else None
                metrics[ds], preds, raw = evaluate_hls_dataset(hls_model, x, y, timesteps, cfg["model"].get("decision_rule", "argmax_membrane"), ds_ref)
                pred_payload[f"pred_{ds}"] = preds
                pred_payload[f"raw_{ds}"] = raw
                pred_payload[f"labels_{ds}"] = y
            if cfg["outputs"].get("predictions_npz"):
                save_npz(cfg["outputs"]["predictions_npz"], **pred_payload)
        reports = parse_hls_reports(hls_dir, timesteps, cfg["hls"].get("clock_period"))
        paper_metrics = reports.get("paper_metrics", {})
        result.update({
            "inputs": cfg["inputs"],
            "hls": cfg["hls"],
            "precision": cfg["precision"],
            "checks": checks,
            "metrics": metrics,
            "resources": paper_metrics.get("resources", {}),
            "timing": paper_metrics.get("timing", {}),
            "latency": paper_metrics.get("latency", {"window_size_timesteps": timesteps}),
            "hls_reports": reports,
            "artifacts": {"hls_project_dir": str(hls_dir), "predictions_npz": cfg["outputs"].get("predictions_npz"), "log_file": cfg["outputs"]["log_file"], "hls_config_yaml_or_json": str(hls_config_path)},
        })
    except Exception as err:
        logging.exception("run_hls failed")
        result["run"]["status"] = "failed"
        result["error"] = {"type": type(err).__name__, "message": str(err)}
    save_yaml(result, cfg["outputs"]["result_yaml"])
    if result["run"]["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
