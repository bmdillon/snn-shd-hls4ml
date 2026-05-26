#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import logging
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_shd.config import load_yaml, resolve_config, save_yaml
from snn_shd.io_utils import load_checkpoint, save_checkpoint, save_npz
from snn_shd.logging_utils import setup_logging
from snn_shd.models import build_model, count_parameters
from snn_shd.qat import materialize_quantized_parameters, quantize_to_fixed
from snn_shd.reproducibility import choose_device, collect_environment, set_seed
from snn_shd.train import EarlyStopping, evaluate_torch, make_optimizer, make_scheduler, reduce_readout_reference, run_sequence


def base_result(run_id, cfg, script, device):
    return {"run": {"id": run_id, "script": script, "timestamp": datetime.now(timezone.utc).isoformat(), "status": "success", "hostname": socket.gethostname()}, "environment": collect_environment(device, Path.cwd()), "config_snapshot": cfg}


def load_data(preprocess_result):
    pre = load_yaml(preprocess_result)
    art = pre["artifacts"]
    return pre, {k: np.load(art[k]) for k in ["x_train", "y_train", "x_val", "y_val", "x_test", "y_test"]}


def evaluate_all_splits(model, data, *, batch_size, device, qat=False, precision=None, readout_precision=None, return_outputs=False):
    metrics = {}
    for split in ["train", "val", "test"]:
        metrics[split] = evaluate_torch(
            model,
            data[f"x_{split}"],
            data[f"y_{split}"],
            qat=qat,
            precision=precision,
            readout_membrane_precision=readout_precision,
            batch_size=batch_size,
            device=device,
            return_outputs=return_outputs,
        )
    return metrics


def strip_outputs(metrics):
    out = {}
    for split, values in metrics.items():
        out[split] = {k: v for k, v in values.items() if k not in {"labels", "predictions", "readout_values"}}
    return out


def split_agreements(left, right):
    return {
        split: float(np.mean(left[split]["predictions"] == right[split]["predictions"]))
        for split in ["train", "val", "test"]
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = resolve_config(load_yaml(args.config), Path.cwd())
    run_id = cfg["run_id"]
    setup_logging(cfg["outputs"]["log_file"])
    device = choose_device(cfg["training"].get("device", "auto"))
    result = base_result(run_id, cfg, Path(__file__).name, device)
    try:
        set_seed(int(cfg["training"].get("seed", 0)))
        pre, data = load_data(cfg["inputs"]["preprocess_result"])
        fp32_res = load_yaml(cfg["inputs"]["fp32_result"])
        model_cfg = copy.deepcopy(fp32_res["model"])
        model_cfg.update(cfg.get("model", {}))
        cfg["model"] = model_cfg
        model = build_model(cfg).to(device)
        ckpt = load_checkpoint(cfg["inputs"]["fp32_checkpoint"], map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        precision = cfg["quantization"]["precision"]
        readout_precision = cfg["quantization"].get("readout_membrane_precision")
        opt = make_optimizer(model, cfg["training"])
        sched = make_scheduler(opt, cfg["training"], int(cfg["training"]["n_epochs"]))
        early = EarlyStopping(cfg.get("early_stopping", {}))
        loss_fn = nn.CrossEntropyLoss()
        batch_size = int(cfg["training"].get("batch_size", 64))
        loader = DataLoader(TensorDataset(torch.from_numpy(data["x_train"]).float(), torch.from_numpy(data["y_train"]).long()), batch_size=batch_size, shuffle=True)
        history = []
        beta_l2 = float(cfg["training"].get("regularization", {}).get("beta_l2", 0.0))
        for epoch in range(1, int(cfg["training"]["n_epochs"]) + 1):
            t0 = time.perf_counter()
            model.train()
            total, correct, n = 0.0, 0, 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                outs = run_sequence(model, xb, qat=True, precision=precision)
                values = reduce_readout_reference(outs, output_mode=model.readout.output_mode, decision_rule=model.readout.decision_rule, beta=float(model.readout.beta), qat=True, readout_membrane_precision=readout_precision)
                loss = loss_fn(values, yb)
                if beta_l2:
                    beta_terms = [torch.mean(module.beta ** 2) for module in model.modules() if hasattr(module, "beta") and torch.is_tensor(module.beta)]
                    if beta_terms:
                        loss = loss + beta_l2 * torch.stack(beta_terms).mean()
                loss.backward()
                opt.step()
                total += float(loss.detach().cpu()) * len(yb)
                correct += int((values.argmax(dim=1) == yb).sum().detach().cpu())
                n += len(yb)
            if cfg["quantization"].get("snap_learned_neuron_params_after_each_epoch", False):
                with torch.no_grad():
                    for module in model.modules():
                        if hasattr(module, "beta") and torch.is_tensor(module.beta):
                            module.beta.data.copy_(quantize_to_fixed(module.beta.data, precision))
            if sched:
                sched.step()
            val_q = evaluate_torch(model, data["x_val"], data["y_val"], qat=True, precision=precision, readout_membrane_precision=readout_precision, batch_size=batch_size, device=device)
            row = {"epoch": epoch, "phase": "qat", "lr": opt.param_groups[0]["lr"], "train_loss_qat": total / max(1, n), "train_accuracy_qat_subset": correct / max(1, n), "val_accuracy_qat": val_q["accuracy"], "elapsed_s": time.perf_counter() - t0}
            if cfg["training"].get("evaluation", {}).get("compute_fp_reference_during_qat", True):
                row["val_accuracy_fp"] = evaluate_torch(model, data["x_val"], data["y_val"], batch_size=batch_size, device=device)["accuracy"]
            history.append(row)
            save_checkpoint(cfg["outputs"]["checkpoint_last_fake_quant"], model, cfg, {"epoch": epoch, "val_accuracy_qat": val_q["accuracy"]})
            if early.best is None or val_q["accuracy"] > early.best:
                save_checkpoint(cfg["outputs"]["checkpoint_best_fake_quant"], model, cfg, {"epoch": epoch, "val_accuracy_qat": val_q["accuracy"]})
            logging.info("epoch %s train_acc_q=%.4f val_acc_q=%.4f", epoch, row["train_accuracy_qat_subset"], val_q["accuracy"])
            if early.update(epoch, val_q["accuracy"], model):
                break
        early.restore(model)
        pre_fp_all = evaluate_all_splits(model, data, batch_size=batch_size, device=device, return_outputs=True)
        pre_q_all = evaluate_all_splits(model, data, batch_size=batch_size, device=device, qat=True, precision=precision, readout_precision=readout_precision, return_outputs=True)
        save_checkpoint(cfg["outputs"]["checkpoint_last_fake_quant"], model, cfg, strip_outputs(pre_q_all))
        save_checkpoint(cfg["outputs"]["checkpoint_best_fake_quant"], model, cfg, strip_outputs(pre_q_all))
        if cfg["quantization"].get("materialize_parameters_after_training", True):
            materialize_quantized_parameters(model, precision)
        mat_fp_all = evaluate_all_splits(model, data, batch_size=batch_size, device=device, return_outputs=True)
        mat_q_all = evaluate_all_splits(model, data, batch_size=batch_size, device=device, qat=True, precision=precision, readout_precision=readout_precision, return_outputs=True)
        save_checkpoint(cfg["outputs"]["checkpoint_materialized"], model, cfg, strip_outputs(mat_q_all))
        pre_fp = pre_fp_all["test"]
        pre_q = pre_q_all["test"]
        mat_fp = mat_fp_all["test"]
        mat_q = mat_q_all["test"]
        save_npz(
            cfg["outputs"]["predictions_npz"],
            labels=pre_fp["labels"],
            pred_fp32=pre_fp["predictions"],
            pred_fake_quant=pre_q["predictions"],
            pred_materialized_fp32=mat_fp["predictions"],
            pred_materialized_fake_quant=mat_q["predictions"],
            values_fp32=pre_fp["readout_values"],
            values_fake_quant=pre_q["readout_values"],
            values_materialized_fp32=mat_fp["readout_values"],
            values_materialized_fake_quant=mat_q["readout_values"],
        )
        result.update({
            "inputs": cfg["inputs"],
            "model": {**cfg["model"], "n_parameters": count_parameters(model)},
            "quantization": cfg["quantization"],
            "history": history,
            "training": {**cfg["training"], "n_epochs_requested": cfg["training"]["n_epochs"], "n_epochs_completed": len(history), "early_stopped": early.stopped_epoch is not None, "best_epoch": early.best_epoch, "stopped_epoch": early.stopped_epoch},
            "metrics": {
                "fp32_reference": {**strip_outputs(pre_fp_all), "test_accuracy": pre_fp["accuracy"]},
                "fake_quant_reference": {**strip_outputs(pre_q_all), "test_accuracy": pre_q["accuracy"]},
                "materialized_fp32_path": {**strip_outputs(mat_fp_all), "test_accuracy": mat_fp["accuracy"]},
                "materialized_fake_quant_path": {**strip_outputs(mat_q_all), "test_accuracy": mat_q["accuracy"]},
                "agreements": {
                    "fp32_vs_fake_quant_test": float(np.mean(pre_fp["predictions"] == pre_q["predictions"])),
                    "fake_quant_pre_vs_materialized_fake_quant_test": float(np.mean(pre_q["predictions"] == mat_q["predictions"])),
                    "fp32_vs_fake_quant": split_agreements(pre_fp_all, pre_q_all),
                    "fake_quant_pre_vs_materialized_fake_quant": split_agreements(pre_q_all, mat_q_all),
                },
            },
            "artifacts": {**cfg["outputs"], "log_file": cfg["outputs"]["log_file"]},
        })
    except Exception as err:
        logging.exception("train_qat failed")
        result["run"]["status"] = "failed"
        result["error"] = {"type": type(err).__name__, "message": str(err)}
    save_yaml(result, cfg["outputs"]["result_yaml"])
    if result["run"]["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
