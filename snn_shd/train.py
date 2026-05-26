from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .models import reset_snn_state
from .qat import fake_quant_ste, maybe_fake_quant


def run_sequence(net, x_seq, qat: bool = False, precision: str | None = None, record_hidden: bool = False):
    reset_snn_state(net)
    outs = []
    hidden_spikes = []
    hook = None
    if record_hidden and hasattr(net, "if1"):
        def _hook(_module, _inp, out):
            spk = out[0] if isinstance(out, tuple) else out
            hidden_spikes.append(spk.detach())
        hook = net.if1.register_forward_hook(_hook)
    try:
        for step in range(x_seq.shape[1]):
            x_t = maybe_fake_quant(x_seq[:, step, :], qat=qat, type_str=precision)
            y_t = net.forward_qat(x_t, precision=precision) if qat else net(x_t)
            outs.append(maybe_fake_quant(y_t, qat=qat, type_str=precision))
    finally:
        if hook is not None:
            hook.remove()
    out = torch.stack(outs, dim=1)
    if record_hidden:
        return out, torch.stack(hidden_spikes, dim=1) if hidden_spikes else None
    return out


def reduce_readout_reference(
    outs,
    output_mode: str = "membrane",
    decision_rule: str = "argmax_membrane",
    beta: float = 1.0,
    qat: bool = False,
    readout_membrane_precision: str | None = None,
):
    if output_mode == "membrane":
        mem = torch.zeros_like(outs[:, 0, :])
        beta_t = torch.as_tensor(beta, device=mem.device, dtype=mem.dtype)
        if qat and readout_membrane_precision is not None:
            beta_t = fake_quant_ste(beta_t, readout_membrane_precision)
        for step in range(outs.shape[1]):
            mem = beta_t * mem + outs[:, step, :]
            mem = maybe_fake_quant(mem, qat=qat, type_str=readout_membrane_precision)
        return mem
    out = outs.sum(dim=1)
    return maybe_fake_quant(out, qat=qat, type_str=readout_membrane_precision)


def predict_from_readout_values(values, decision_rule: str = "argmax_membrane"):
    if decision_rule == "binary_logit":
        return (values[:, 1] - values[:, 0] > 0).long()
    return values.argmax(dim=1).long()


def _readout_kwargs(model):
    readout = model.readout
    return {
        "output_mode": getattr(readout, "output_mode", "membrane"),
        "decision_rule": getattr(readout, "decision_rule", "argmax_membrane"),
        "beta": float(getattr(readout, "beta", 1.0)),
    }


def evaluate_torch(
    model,
    x,
    y,
    *,
    qat: bool = False,
    precision: str | None = None,
    readout_membrane_precision: str | None = None,
    batch_size: int = 256,
    device: str = "cpu",
    return_outputs: bool = False,
):
    model.eval()
    x_t = torch.as_tensor(x, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.long)
    loader = DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=False)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    preds_all, values_all, labels_all = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            outs = run_sequence(model, xb, qat=qat, precision=precision)
            values = reduce_readout_reference(
                outs,
                **_readout_kwargs(model),
                qat=qat,
                readout_membrane_precision=readout_membrane_precision,
            )
            preds = predict_from_readout_values(values, getattr(model.readout, "decision_rule", "argmax_membrane"))
            total_loss += float(loss_fn(values, yb).detach().cpu())
            preds_all.append(preds.cpu())
            values_all.append(values.cpu())
            labels_all.append(yb.cpu())
    preds_np = torch.cat(preds_all).numpy()
    labels_np = torch.cat(labels_all).numpy()
    values_np = torch.cat(values_all).numpy()
    result = {
        "accuracy": float(np.mean(preds_np == labels_np)) if labels_np.size else 0.0,
        "n_samples": int(labels_np.size),
        "loss": float(total_loss / max(1, labels_np.size)),
    }
    if return_outputs:
        result.update({"predictions": preds_np, "readout_values": values_np, "labels": labels_np})
    return result


class EarlyStopping:
    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("enabled", False))
        self.monitor = cfg.get("monitor", "val_accuracy")
        self.mode = cfg.get("mode", "max")
        self.patience = int(cfg.get("patience", 10))
        self.min_delta = float(cfg.get("min_delta", 0.0))
        self.restore_best = bool(cfg.get("restore_best", True))
        self.best = None
        self.best_epoch = None
        self.best_state = None
        self.wait = 0
        self.stopped_epoch = None

    def update(self, epoch: int, value: float, model) -> bool:
        if not self.enabled:
            return False
        improved = self.best is None
        if self.best is not None:
            improved = value > self.best + self.min_delta if self.mode == "max" else value < self.best - self.min_delta
        if improved:
            self.best = value
            self.best_epoch = epoch
            self.best_state = copy.deepcopy(model.state_dict())
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                return True
        return False

    def restore(self, model) -> None:
        if self.restore_best and self.best_state is not None:
            model.load_state_dict(self.best_state)


def make_optimizer(model, cfg: dict):
    opt = cfg.get("optimizer", {})
    if opt.get("name", "adam").lower() != "adam":
        raise ValueError("Only Adam optimizer is currently implemented.")
    return torch.optim.Adam(model.parameters(), lr=float(opt.get("lr", 1e-3)), weight_decay=float(opt.get("weight_decay", 0.0)))


def make_scheduler(optimizer, cfg: dict, n_epochs: int):
    sched = cfg.get("scheduler", {})
    if sched.get("name", "cosine").lower() == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs), eta_min=float(sched.get("eta_min", 1e-4)))
    if sched.get("name", "none").lower() in {"none", "null"}:
        return None
    raise ValueError(f"Unsupported scheduler: {sched.get('name')}")
