# SNN SHD hls4ml

Reusable code for SHD dense LIF spiking neural network experiments and hls4ml
conversion.

This repository is a clean code release: it includes the Python package,
command-line scripts, tests, and base configuration templates. Generated
datasets, checkpoints, predictions, logs, HLS projects, experiment outputs, and
paper draft files are intentionally not tracked.

## Layout

- `snn_shd/`: reusable package code
- `scripts/`: preprocessing, training, QAT, hls4ml, and k-fold entry points
- `runs/configs/base/`: minimal base config templates
- `runs/experiments/configs/`: small representative experiment configs
- `runs/{results,models,logs,predictions,experiments}/`: generated output roots
- `tests/`: unit and sanity tests
- `data/hdspikes/`: local SHD data location, not tracked

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For hls4ml/Vitis workflows, also activate the relevant Xilinx environment for
your installation, for example:

```bash
source /tools/Xilinx/Vitis/2024.1/settings64.sh
source /tools/Xilinx/Vivado/2024.1/settings64.sh
```

## Base Workflow

Use a representative experiment config for the standard h64 8-bit QAT flow:

```bash
python scripts/run_kfold_preprocess.py --config runs/experiments/configs/preprocess/shd_t140_pool70_k10.yaml
python scripts/run_kfold_fp32.py --config runs/experiments/configs/fp32/h64_k10.yaml
python scripts/run_kfold_qat.py --config runs/experiments/configs/qat/h64_8_4_k10.yaml
python scripts/run_kfold_hls.py --config runs/experiments/configs/hls_csim/h64_8_4_k10.yaml
python scripts/run_hls_hardware.py --config runs/experiments/configs/hls_hardware/h64_8_4.yaml
python scripts/run_kfold_neurobench.py --config runs/experiments/configs/neurobench/qat_h64_8_4_k10.yaml
```

For single-stage debugging, copy a base config from `runs/configs/base/`, edit
the paths and run ID, then run the relevant stage:

```bash
python scripts/preprocess_data.py --config runs/configs/base/preprocess_shd_t140_pool70.yaml
python scripts/train_fp32.py --config runs/configs/base/train_fp32_dense_lif.yaml
python scripts/train_qat.py --config runs/configs/base/train_qat_dense_lif.yaml
python scripts/run_hls.py --config runs/configs/base/hls_dense_lif_vitis_zcu102.yaml
```

The k-fold scripts are also available under `scripts/`; pass them configs that
extend the same base templates.

For an executable walkthrough that writes compact demo configs and runs the
single-stage workflow end to end, see `notebooks/end_to_end_demo.ipynb`.

## Tests

```bash
pytest
```
