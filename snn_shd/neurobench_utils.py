from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .models import reset_snn_state
from .train import run_sequence


class NeuroBenchStepAdapter(nn.Module):
    def __init__(self, step_model):
        super().__init__()
        self.step_model = step_model

    def forward(self, x_t):
        y = self.step_model(x_t)
        if isinstance(y, tuple):
            return y
        return y, None

    def reset(self):
        reset_snn_state(self.step_model)


class NeuroBenchReadoutPostprocessor:
    def __init__(self, decision_rule="argmax_membrane", class_threshold=5):
        self.decision_rule = decision_rule
        self.class_threshold = class_threshold

    def __call__(self, preds):
        if isinstance(preds, tuple):
            preds = preds[0]
        if isinstance(preds, np.ndarray):
            preds = torch.from_numpy(preds)
        if not torch.is_tensor(preds):
            preds = torch.as_tensor(preds)
        counts = preds.sum(dim=1) if preds.ndim == 3 else preds
        if self.decision_rule == "binary_logit":
            return (counts[:, 1] - counts[:, 0] > 0).long()
        if self.decision_rule in {"argmax_spike_count", "argmax_membrane"}:
            return counts.argmax(dim=1).long()
        reached = counts >= self.class_threshold
        return torch.where(reached.any(dim=1), reached.float().argmax(dim=1), counts.argmax(dim=1)).long()


def local_snn_activity(model, x, *, batch_size=64, device="cpu", qat: bool = False, precision: str | None = None):
    x_np = np.asarray(x, dtype=np.float32)
    n_entries = np.prod(x_np.shape)
    out = {
        "mean_input_spikes_per_sample": float(x_np.sum() / max(1, x_np.shape[0])),
        "mean_input_spikes_per_timestep": float(x_np.sum() / max(1, x_np.shape[0] * x_np.shape[1])),
        "input_sparsity": float(1.0 - np.count_nonzero(x_np) / max(1, n_entries)),
    }
    model.eval()
    spikes = []
    with torch.no_grad():
        for start in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[start:start + batch_size]).float().to(device)
            _, hidden = run_sequence(model, xb, record_hidden=True)
            if hidden is not None:
                spikes.append(hidden.cpu())
    if spikes:
        h = torch.cat(spikes).numpy()
        out.update({
            "hidden_firing_rate": float(h.mean()),
            "mean_hidden_spikes_per_sample": float(h.sum() / max(1, h.shape[0])),
            "hidden_activation_sparsity": float(1.0 - np.count_nonzero(h) / max(1, np.prod(h.shape))),
        })
    return out


def try_neurobench(
    model,
    x,
    y,
    device="cpu",
    batch_size=64,
    *,
    qat: bool = False,
    precision: str | None = None,
    readout_membrane_precision: str | None = None,
):
    try:
        import neurobench  # noqa: F401
        from neurobench.models import SNNTorchModel
        from neurobench.benchmarks import Benchmark
        from neurobench.metrics.static import Footprint, ConnectionSparsity
        from neurobench.metrics.workload import ClassificationAccuracy, ActivationSparsity, SynapticOperations
    except Exception as err:
        return {"available": False, "error": str(err)}
    try:
        ds = torch.utils.data.TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size)
        nb_model = SNNTorchModel(NeuroBenchStepAdapter(model))
        benchmark = Benchmark(
            nb_model,
            loader,
            [],
            [NeuroBenchReadoutPostprocessor(getattr(model.readout, "decision_rule", "argmax_membrane"))],
            [
                [Footprint, ConnectionSparsity],
                [ClassificationAccuracy, ActivationSparsity, SynapticOperations],
            ],
        )
        return {
            "available": True,
            "runtime": {
                "qat": False,
                "mode": "regular_forward_for_activity_metrics",
                "requested_qat": bool(qat),
                "precision": precision,
                "readout_membrane_precision": readout_membrane_precision,
            },
            "raw": benchmark.run(),
        }
    except Exception as err:
        return {"available": True, "error": str(err)}
