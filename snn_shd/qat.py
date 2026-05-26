from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_fixed_type(type_str: str):
    if type_str is None:
        raise ValueError("A precision string is required.")
    m = re.match(r"ap_fixed<\s*(\d+)\s*,\s*(\d+)(?:\s*,[^>]*)?>", type_str)
    if m:
        w, i = int(m.group(1)), int(m.group(2))
        f = w - i
        return w, i, f, -(2 ** (i - 1)), 2 ** (i - 1) - 2 ** (-f), 2 ** (-f)
    m = re.match(r"ap_int<\s*(\d+)(?:\s*,[^>]*)?>", type_str)
    if m:
        w = int(m.group(1))
        return w, w, 0, -(2 ** (w - 1)), 2 ** (w - 1) - 1, 1.0
    raise ValueError(f"Could not parse fixed-point type: {type_str}")


def quantize_to_fixed(x, type_str: str):
    _, _, _, qmin, qmax, step = parse_fixed_type(type_str)
    return torch.round(torch.clamp(x, qmin, qmax) / step) * step


def fake_quant_ste(x, type_str: str):
    q = quantize_to_fixed(x, type_str)
    return x + (q - x).detach()


def maybe_fake_quant(x, qat: bool = False, type_str: str | None = None):
    if qat and type_str is not None:
        return fake_quant_ste(x, type_str)
    return x


def linear_qat(linear: nn.Linear, x, qat: bool = False, precision: str | None = None):
    weight = maybe_fake_quant(linear.weight, qat=qat, type_str=precision)
    bias = maybe_fake_quant(linear.bias, qat=qat, type_str=precision) if linear.bias is not None else None
    return F.linear(x, weight, bias)


def tensor_like_param(value, ref):
    if torch.is_tensor(value):
        return value.to(device=ref.device, dtype=ref.dtype)
    return torch.as_tensor(value, device=ref.device, dtype=ref.dtype)


def spike_ste(x, slope: float = 10.0):
    hard = (x > 0).to(x.dtype)
    soft = torch.sigmoid(slope * x)
    return hard + (soft - soft.detach())


def lif_qat_step(lif_module, input_current, owner, state_name: str, precision: str):
    mem = getattr(owner, state_name, None)
    if mem is None or tuple(mem.shape) != tuple(input_current.shape):
        mem = torch.zeros_like(input_current)

    beta = maybe_fake_quant(tensor_like_param(getattr(lif_module, "beta", 1.0), input_current), True, precision)
    threshold = maybe_fake_quant(tensor_like_param(getattr(lif_module, "threshold", 1.0), input_current), True, precision)
    mem = maybe_fake_quant(beta * mem + input_current, True, precision)
    spk = spike_ste(mem - threshold)

    reset_mechanism = getattr(lif_module, "reset_mechanism", "subtract")
    if reset_mechanism != "subtract":
        raise NotImplementedError(f"QAT LIF only supports subtract reset, got {reset_mechanism!r}.")
    mem = maybe_fake_quant(mem - spk * threshold, True, precision)
    setattr(owner, state_name, mem)
    return spk, mem


def materialize_quantized_parameters(net: nn.Module, type_str: str) -> None:
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.copy_(quantize_to_fixed(module.weight.data, type_str))
                if module.bias is not None:
                    module.bias.data.copy_(quantize_to_fixed(module.bias.data, type_str))
        for module in net.modules():
            if hasattr(module, "beta") and torch.is_tensor(module.beta):
                module.beta.data.copy_(quantize_to_fixed(module.beta.data, type_str))
            if hasattr(module, "threshold") and torch.is_tensor(module.threshold):
                module.threshold.data.copy_(quantize_to_fixed(module.threshold.data, type_str))
