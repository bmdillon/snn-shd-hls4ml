import copy
import importlib
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from snn_shd.data import build_pooled_channel_map, channel_scale_from_map, dense_one_sample
from snn_shd.hls import convert_model, make_hls_config
from snn_shd.models import build_model
from snn_shd.qat import materialize_quantized_parameters, parse_fixed_type, quantize_to_fixed
from snn_shd.train import reduce_readout_reference, run_sequence


def model_cfg():
    return {
        "model": {
            "architecture": "dense_lif_readout",
            "n_input_channels": 70,
            "n_classes": 20,
            "timesteps": 5,
            "hidden": 8,
            "hidden_beta": 0.75,
            "hidden_threshold": 1.0,
            "hidden_learn_beta": True,
            "reset_mechanism": "subtract",
            "output_mode": "membrane",
            "decision_rule": "argmax_membrane",
            "readout_beta": 1.0,
            "out_threshold": 1000.0,
        }
    }


def test_fixed_parser_and_quantizer():
    assert parse_fixed_type("ap_fixed<8,4,AP_RND_CONV,AP_SAT>") == (8, 4, 4, -8, 7.9375, 0.0625)
    assert parse_fixed_type("ap_int<8>") == (8, 8, 0, -128, 127, 1.0)
    x = torch.tensor([-10.0, -0.03, 0.03, 10.0])
    q = quantize_to_fixed(x, "ap_fixed<8,4,AP_RND_CONV,AP_SAT>")
    assert q.min() >= -8
    assert q.max() <= 7.9375


def test_model_sequence_shapes_and_qat():
    model = build_model(model_cfg())
    xb = torch.randn(3, 5, 70)
    out = run_sequence(model, xb)
    assert out.shape == (3, 5, 20)
    values = reduce_readout_reference(out, output_mode="membrane", decision_rule="argmax_membrane")
    assert values.shape == (3, 20)
    out_q = run_sequence(model, xb, qat=True, precision="ap_fixed<8,4,AP_RND_CONV,AP_SAT>")
    assert out_q.shape == (3, 5, 20)


def test_spike_output_beta_can_be_learned():
    cfg = copy.deepcopy(model_cfg())
    cfg["model"].update(
        {
            "output_mode": "spike",
            "decision_rule": "argmax_spike_count",
            "out_beta": 0.875,
            "out_learn_beta": True,
            "out_threshold": 0.5,
            "out_learn_threshold": True,
        }
    )
    model = build_model(cfg)
    assert hasattr(model, "if2")
    assert torch.is_tensor(model.if2.beta)
    assert model.if2.beta.requires_grad
    assert torch.allclose(model.if2.beta.detach(), torch.as_tensor(0.875))
    assert torch.is_tensor(model.if2.threshold)
    assert model.if2.threshold.requires_grad
    assert torch.allclose(model.if2.threshold.detach(), torch.as_tensor(0.5))

    xb = torch.randn(3, 5, 70)
    out_q = run_sequence(model, xb, qat=True, precision="ap_fixed<8,4,AP_RND_CONV,AP_SAT>")
    assert out_q.shape == (3, 5, 20)


def test_snn_readout_imports_from_hls4ml_contrib(monkeypatch):
    import snn_shd.models as models

    class FakeSNNReadout(nn.Module):
        def __init__(self, n_classes, window_size, decision_rule="argmax_membrane", output_mode="membrane", beta=1.0):
            super().__init__()
            self.n_classes = n_classes
            self.window_size = window_size
            self.decision_rule = decision_rule
            self.output_mode = output_mode
            self.beta = beta

        def forward(self, x):
            return x

    fake_hls4ml = types.ModuleType("hls4ml")
    fake_contrib = types.ModuleType("hls4ml.contrib")
    fake_snntorch = types.ModuleType("hls4ml.contrib.snntorch")
    fake_hls4ml.__path__ = []
    fake_contrib.__path__ = []
    fake_hls4ml.contrib = fake_contrib
    fake_contrib.snntorch = fake_snntorch
    fake_snntorch.SNNReadout = FakeSNNReadout

    try:
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "hls4ml", fake_hls4ml)
            m.setitem(sys.modules, "hls4ml.contrib", fake_contrib)
            m.setitem(sys.modules, "hls4ml.contrib.snntorch", fake_snntorch)
            reloaded = importlib.reload(models)
            assert reloaded.SNNReadout is FakeSNNReadout
            assert isinstance(reloaded.build_model(model_cfg()).readout, FakeSNNReadout)
    finally:
        importlib.reload(models)


def test_hls4ml_ignores_redundant_snn_precision_keys(tmp_path):
    pytest.importorskip("hls4ml")

    cfg = model_cfg()
    cfg["hls"] = {
        "granularity": "name",
        "backend": "Vitis",
        "reuse_factor": 1,
        "output_dir": str(tmp_path / "hls_probe"),
        "project_name": "probe",
        "io_type": "io_stream",
    }
    cfg["precision"] = {
        "default": "ap_fixed<10,4,AP_RND_CONV,AP_SAT>",
        "accum": "ap_fixed<24,12,AP_RND_CONV,AP_SAT>",
        "readout_membrane": "ap_fixed<16,7,AP_RND_CONV,AP_SAT>",
        "readout_result": "ap_fixed<16,7,AP_RND_CONV,AP_SAT>",
    }
    model = build_model(cfg).eval()
    hls_cfg = make_hls_config(model, cfg, {"n_input_channels": cfg["model"]["n_input_channels"]})

    ignored_precision = "ap_fixed<6,2,AP_RND_CONV,AP_SAT>"
    ignored_top_level = "ap_fixed<14,6,AP_RND_CONV,AP_SAT>"
    hls_cfg["LayerName"]["if1"]["Precision"].update(
        {"weight": ignored_precision, "bias": ignored_precision, "accum": ignored_precision}
    )
    hls_cfg["LayerName"]["if1"].update(
        {"beta_t": ignored_top_level, "threshold_t": ignored_top_level, "membrane_t": ignored_top_level}
    )
    hls_cfg["LayerName"]["readout"]["Precision"].update(
        {"weight": ignored_precision, "bias": ignored_precision, "accum": ignored_precision}
    )
    hls_cfg["LayerName"]["readout"]["membrane_t"] = ignored_top_level

    hls_model = convert_model(model, hls_cfg, cfg)
    layers = {layer.name: layer for layer in hls_model.get_layers()}

    assert set(layers["if1"].types) == {"result_t", "beta_t", "threshold_t", "membrane_t"}
    assert set(layers["readout"].types) == {"result_t", "membrane_t"}
    assert str(layers["if1"].types["beta_t"].precision) == "fixed<10,4,RND_CONV,SAT,0>"
    assert str(layers["if1"].types["threshold_t"].precision) == "fixed<10,4,RND_CONV,SAT,0>"
    assert str(layers["if1"].types["membrane_t"].precision) == "fixed<10,4,RND_CONV,SAT,0>"
    assert str(layers["readout"].types["membrane_t"].precision) == "fixed<16,7,RND_CONV,SAT,0>"


def test_two_hidden_layer_sequence_shapes_and_qat():
    cfg = copy.deepcopy(model_cfg())
    cfg["model"].update({"hidden_layers": 2, "hidden2": 6, "dropout": 0.1})
    model = build_model(cfg)
    model.eval()
    xb = torch.randn(3, 5, 70)
    out = run_sequence(model, xb)
    assert out.shape == (3, 5, 20)
    out_q = run_sequence(model, xb, qat=True, precision="ap_fixed<8,4,AP_RND_CONV,AP_SAT>")
    assert out_q.shape == (3, 5, 20)


def test_materialize_linear_grid():
    model = build_model(model_cfg())
    materialize_quantized_parameters(model, "ap_fixed<8,4,AP_RND_CONV,AP_SAT>")
    step = 2 ** -4
    for p in [model.fc1.weight, model.fc2.weight]:
        scaled = p.detach() / step
        assert torch.allclose(scaled, torch.round(scaled))


def test_pooled_channel_mapping_averages_binary_source_channels():
    channel_map = build_pooled_channel_map(start=0, stop=20, pool_size=10, n_total_channels=20)
    channel_scale = channel_scale_from_map(channel_map, n_input_channels=2, mode="average")
    times = np.array([0.01, 0.01, 0.01, 0.21], dtype=np.float32)
    units = np.array([0, 1, 1, 10], dtype=np.int64)
    x = dense_one_sample(
        times,
        units,
        channel_map,
        timesteps=2,
        sample_duration_s=0.4,
        n_input_channels=2,
        binary_input=True,
        channel_scale=channel_scale,
    )
    assert x[0, 0] == np.float32(0.2)
    assert x[1, 1] == np.float32(0.1)
