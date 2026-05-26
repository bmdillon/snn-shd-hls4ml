from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np


def hls_tools_available() -> bool:
    return shutil.which("vitis_hls") is not None or shutil.which("vivado_hls") is not None or shutil.which("vivado") is not None


def make_hls_config(step_model, config: dict, metadata: dict):
    import hls4ml

    hls_cfg = config["hls"]
    precision_cfg = config["precision"]
    reuse_factor = int(hls_cfg.get("reuse_factor", 1))
    layer_reuse_factors = hls_cfg.get("layer_reuse_factors", {}) or {}
    strategy = hls_cfg.get("strategy")
    layer_strategies = hls_cfg.get("layer_strategies", {}) or {}
    cfg = hls4ml.utils.config_from_pytorch_model(
        step_model,
        input_shape=(int(metadata["n_input_channels"]),),
        granularity=hls_cfg.get("granularity", "name"),
        backend=hls_cfg.get("backend", "Vitis"),
        default_precision=precision_cfg["default"],
    )
    cfg["Model"]["ReuseFactor"] = reuse_factor
    if strategy is not None:
        cfg["Model"]["Strategy"] = strategy
    if "bram_factor" in hls_cfg:
        cfg["Model"]["BramFactor"] = int(hls_cfg["bram_factor"])
    cfg["Model"].setdefault("Precision", {})["default"] = precision_cfg["default"]
    for layer_name, layer_cfg in cfg.get("LayerName", {}).items():
        layer_precision = layer_cfg.setdefault("Precision", {})
        layer_precision["result"] = precision_cfg["default"]
        if "ReuseFactor" in layer_cfg:
            layer_precision["weight"] = precision_cfg["default"]
            layer_precision["bias"] = precision_cfg["default"]
            layer_precision["accum"] = precision_cfg.get("accum", precision_cfg["default"])
            layer_cfg["ReuseFactor"] = int(layer_reuse_factors.get(layer_name, reuse_factor))
        if strategy is not None and "ReuseFactor" in layer_cfg:
            layer_cfg["Strategy"] = layer_strategies.get(layer_name, strategy)
        if layer_name.startswith("if"):
            for key in ("beta", "threshold", "membrane"):
                layer_precision[key] = precision_cfg["default"]
        if layer_name == "readout":
            layer_precision["result"] = precision_cfg.get("readout_result", precision_cfg["default"])
            layer_precision["membrane"] = precision_cfg.get("readout_membrane", precision_cfg["default"])
    return cfg


def convert_model(model, hls_config: dict, config: dict):
    import hls4ml

    h = config["hls"]
    return hls4ml.converters.convert_from_pytorch_model(
        model,
        output_dir=str(h["output_dir"]),
        project_name=h.get("project_name", "test"),
        backend=h.get("backend", "Vitis"),
        io_type=h.get("io_type", "io_stream"),
        hls_config=hls_config,
        part=h.get("part"),
        clock_period=h.get("clock_period"),
        clock_uncertainty=h.get("clock_uncertainty"),
    )


def assert_fixed_window_reset_was_generated(hls_dir: str | Path, window_size: int) -> bool:
    parameters_h = Path(hls_dir) / "firmware" / "parameters.h"
    text = parameters_h.read_text(encoding="utf-8")
    expected = f"static const unsigned window_size = {window_size};"
    if expected not in text:
        raise RuntimeError(f"{parameters_h} does not contain {expected!r}; HLS state may leak between samples.")
    return True


def _as_array(y_step):
    if isinstance(y_step, tuple):
        y_step = y_step[0]
    if isinstance(y_step, dict):
        y_step = y_step[next(iter(y_step.keys()))]
    return np.asarray(y_step)


def predict_hls_sequences(hls_model, x_seq, timesteps: int, decision_rule: str = "argmax_membrane", return_raw: bool = False):
    values = []
    raw_outputs = []
    for sample in range(x_seq.shape[0]):
        last = None
        for step in range(timesteps):
            x_step = x_seq[sample, step, :].astype(np.float32)[None, :]
            last = hls_model.predict(x_step)
        arr = _as_array(last)
        raw_outputs.append(arr)
        flat = arr.reshape(-1)
        if flat.size == 1:
            values.append(float(flat[0]))
        elif decision_rule == "binary_logit":
            values.append(float(flat[1] - flat[0]))
        else:
            values.append(int(np.argmax(flat)))
    values = np.asarray(values, dtype=np.float32)
    if return_raw:
        return values, raw_outputs
    return values


def values_to_predictions(values, decision_rule: str = "argmax_membrane"):
    if decision_rule == "binary_logit":
        return (values > 0).astype(np.int64)
    return np.rint(values).astype(np.int64)


def evaluate_hls_dataset(hls_model, x, y, timesteps: int, decision_rule: str, reference=None):
    t0 = time.perf_counter()
    raw_values = predict_hls_sequences(hls_model, x, timesteps, decision_rule)
    elapsed = time.perf_counter() - t0
    preds = values_to_predictions(raw_values, decision_rule)
    out = {
        "accuracy": float(np.mean(preds == y)) if len(y) else 0.0,
        "n_samples": int(len(y)),
        "throughput_samples_per_s_wallclock": float(len(y) / elapsed) if elapsed > 0 else None,
    }
    if reference is not None:
        out["hls_vs_reference_agreement"] = float(np.mean(preds == reference[: len(preds)]))
    return out, preds, raw_values
