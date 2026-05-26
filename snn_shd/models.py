from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn

from .qat import lif_qat_step, linear_qat, maybe_fake_quant

try:
    from hls4ml.contrib.snntorch import SNNReadout
except Exception:

    class SNNReadout(nn.Module):
        def __init__(self, n_classes, window_size, decision_rule="argmax_membrane", output_mode="membrane", beta=1.0):
            super().__init__()
            self.n_classes = n_classes
            self.window_size = window_size
            self.decision_rule = decision_rule
            self.output_mode = output_mode
            self.beta = beta

        def forward(self, x):
            return x


class ReadoutSNN(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.model_config = dict(cfg)
        self.hidden_layers = int(cfg.get("hidden_layers", 1))
        if self.hidden_layers not in {1, 2}:
            raise ValueError(f"Unsupported hidden_layers={self.hidden_layers}; expected 1 or 2.")
        self.hidden2 = int(cfg.get("hidden2", cfg["hidden"]))
        self.dropout_p = float(cfg.get("dropout", 0.0))
        self.fc1 = nn.Linear(int(cfg["n_input_channels"]), int(cfg["hidden"]))
        self.if1 = snn.Leaky(
            beta=float(cfg.get("hidden_beta", 0.75)),
            threshold=float(cfg.get("hidden_threshold", 1.0)),
            learn_beta=bool(cfg.get("hidden_learn_beta", True)),
            reset_mechanism=cfg.get("reset_mechanism", "subtract"),
        )
        if self.hidden_layers == 2:
            self.fc_hidden2 = nn.Linear(int(cfg["hidden"]), self.hidden2)
            self.if_hidden2 = snn.Leaky(
                beta=float(cfg.get("hidden2_beta", cfg.get("hidden_beta", 0.75))),
                threshold=float(cfg.get("hidden2_threshold", cfg.get("hidden_threshold", 1.0))),
                learn_beta=bool(cfg.get("hidden2_learn_beta", cfg.get("hidden_learn_beta", True))),
                reset_mechanism=cfg.get("reset_mechanism", "subtract"),
            )
            readout_in = self.hidden2
        else:
            readout_in = int(cfg["hidden"])
        self.fc2 = nn.Linear(readout_in, int(cfg["n_classes"]))
        self.output_mode = cfg.get("output_mode", "membrane")
        if self.output_mode != "membrane":
            self.if2 = snn.Leaky(
                beta=float(cfg.get("out_beta", 1.0)),
                threshold=float(cfg.get("out_threshold", 0.5)),
                learn_beta=bool(cfg.get("out_learn_beta", False)),
                learn_threshold=bool(cfg.get("out_learn_threshold", False)),
                reset_mechanism=cfg.get("reset_mechanism", "subtract"),
            )
        self.readout = SNNReadout(
            n_classes=int(cfg["n_classes"]),
            window_size=int(cfg["timesteps"]),
            decision_rule=cfg.get("decision_rule", "argmax_membrane"),
            output_mode=self.output_mode,
            beta=float(cfg.get("readout_beta", 1.0)),
        )
        self.reset_qat_state()

    def reset_qat_state(self):
        self._qat_if1_mem = None
        self._qat_if_hidden2_mem = None
        self._qat_if2_mem = None

    def _dropout(self, x):
        if self.dropout_p <= 0.0:
            return x
        return F.dropout(x, p=self.dropout_p, training=self.training)

    def forward(self, x_t):
        x_t = self.fc1(x_t)
        x_t, _ = self.if1(x_t)
        x_t = self._dropout(x_t)
        if self.hidden_layers == 2:
            x_t = self.fc_hidden2(x_t)
            x_t, _ = self.if_hidden2(x_t)
            x_t = self._dropout(x_t)
        x_t = self.fc2(x_t)
        if self.readout.output_mode == "membrane":
            return self.readout(x_t)
        spk2, _ = self.if2(x_t)
        return self.readout(spk2)

    def forward_qat(self, x_t, precision=None):
        x_t = maybe_fake_quant(linear_qat(self.fc1, x_t, qat=True, precision=precision), True, precision)
        x_t, _ = lif_qat_step(self.if1, x_t, self, "_qat_if1_mem", precision)
        x_t = self._dropout(x_t)
        if self.hidden_layers == 2:
            x_t = maybe_fake_quant(linear_qat(self.fc_hidden2, x_t, qat=True, precision=precision), True, precision)
            x_t, _ = lif_qat_step(self.if_hidden2, x_t, self, "_qat_if_hidden2_mem", precision)
            x_t = self._dropout(x_t)
        x_t = maybe_fake_quant(linear_qat(self.fc2, x_t, qat=True, precision=precision), True, precision)
        if self.readout.output_mode == "membrane":
            return self.readout(x_t)
        spk2, _ = lif_qat_step(self.if2, x_t, self, "_qat_if2_mem", precision)
        return self.readout(spk2)


def build_model(config: dict) -> nn.Module:
    cfg = dict(config.get("model", config))
    if cfg.get("architecture", "dense_lif_readout") != "dense_lif_readout":
        raise ValueError(f"Unsupported architecture: {cfg.get('architecture')}")
    for key in ("n_input_channels", "n_classes", "timesteps", "hidden"):
        if key not in cfg:
            raise KeyError(f"model.{key} is required")
    return ReadoutSNN(cfg)


def reset_snn_state(net):
    if hasattr(net, "reset_qat_state"):
        net.reset_qat_state()
    for module in net.modules():
        if module is net:
            continue
        if hasattr(module, "reset_hidden"):
            module.reset_hidden()
        elif hasattr(module, "reset_mem"):
            module.reset_mem()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
