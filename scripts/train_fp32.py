#!/usr/bin/env python
from __future__ import annotations

import argparse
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
from snn_shd.io_utils import save_checkpoint, save_npz
from snn_shd.logging_utils import setup_logging
from snn_shd.models import build_model, count_parameters
from snn_shd.reproducibility import choose_device, collect_environment, set_seed
from snn_shd.train import EarlyStopping, evaluate_torch, make_optimizer, make_scheduler, reduce_readout_reference, run_sequence


def base_result(run_id, cfg, script, device):
    return {"run": {"id": run_id, "script": script, "timestamp": datetime.now(timezone.utc).isoformat(), "status": "success", "hostname": socket.gethostname()}, "environment": collect_environment(device, Path.cwd()), "config_snapshot": cfg}


def _load_data(preprocess_result):
    pre = load_yaml(preprocess_result)
    art = pre["artifacts"]
    return pre, {k: np.load(art[k]) for k in ["x_train", "y_train", "x_val", "y_val", "x_test", "y_test"]}


def fill_model_metadata(cfg, pre):
    model = cfg.setdefault("model", {})
    stats = pre["stats"]
    shape = stats["input_shape_train"]
    model.setdefault("n_input_channels", int(shape[2]))
    model.setdefault("timesteps", int(shape[1]))
    model.setdefault("n_classes", int(stats["n_classes"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = resolve_config(load_yaml(args.config), Path.cwd())
    run_id = cfg["run_id"]
    setup_logging(cfg["outputs"]["log_file"])
    device = choose_device(cfg.get("training", {}).get("device", "auto"))
    result = base_result(run_id, cfg, Path(__file__).name, device)
    try:
        set_seed(int(cfg["training"].get("seed", 0)))
        pre, data = _load_data(cfg["inputs"]["preprocess_result"])
        fill_model_metadata(cfg, pre)
        model = build_model(cfg).to(device)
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
                outs = run_sequence(model, xb)
                values = reduce_readout_reference(outs, output_mode=model.readout.output_mode, decision_rule=model.readout.decision_rule, beta=float(model.readout.beta))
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
            if sched:
                sched.step()
            val = evaluate_torch(model, data["x_val"], data["y_val"], batch_size=batch_size, device=device)
            row = {"epoch": epoch, "phase": "fp32", "lr": opt.param_groups[0]["lr"], "train_loss": total / max(1, n), "train_accuracy_subset": correct / max(1, n), "val_loss": val["loss"], "val_accuracy": val["accuracy"], "elapsed_s": time.perf_counter() - t0}
            history.append(row)
            logging.info("epoch %s train_acc=%.4f val_acc=%.4f", epoch, row["train_accuracy_subset"], val["accuracy"])
            save_checkpoint(cfg["outputs"]["checkpoint_last"], model, cfg, {"epoch": epoch, "val_accuracy": val["accuracy"]})
            if early.best is None or val["accuracy"] > early.best:
                save_checkpoint(cfg["outputs"]["checkpoint_best"], model, cfg, {"epoch": epoch, "val_accuracy": val["accuracy"]})
            if early.update(epoch, val["accuracy"], model):
                break
        early.restore(model)
        metrics = {
            "train": evaluate_torch(model, data["x_train"], data["y_train"], batch_size=batch_size, device=device),
            "val": evaluate_torch(model, data["x_val"], data["y_val"], batch_size=batch_size, device=device),
            "test": evaluate_torch(model, data["x_test"], data["y_test"], batch_size=batch_size, device=device, return_outputs=True),
        }
        save_checkpoint(cfg["outputs"]["checkpoint_last"], model, cfg, metrics)
        save_checkpoint(cfg["outputs"]["checkpoint_best"], model, cfg, metrics)
        test_out = metrics["test"]
        save_npz(cfg["outputs"]["predictions_npz"], labels=test_out.pop("labels"), predictions=test_out.pop("predictions"), readout_values=test_out.pop("readout_values"))
        result.update({
            "inputs": cfg["inputs"],
            "model": {**cfg["model"], "hidden_beta_initial": cfg["model"].get("hidden_beta"), "n_parameters": count_parameters(model)},
            "training": {**cfg["training"], "n_epochs_requested": cfg["training"]["n_epochs"], "n_epochs_completed": len(history), "early_stopped": early.stopped_epoch is not None, "best_epoch": early.best_epoch, "stopped_epoch": early.stopped_epoch, "optimizer": cfg["training"].get("optimizer"), "scheduler": cfg["training"].get("scheduler")},
            "history": history,
            "metrics": metrics,
            "artifacts": {**cfg["outputs"], "log_file": cfg["outputs"]["log_file"]},
        })
    except Exception as err:
        logging.exception("train_fp32 failed")
        result["run"]["status"] = "failed"
        result["error"] = {"type": type(err).__name__, "message": str(err)}
    save_yaml(result, cfg["outputs"]["result_yaml"])
    if result["run"]["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
