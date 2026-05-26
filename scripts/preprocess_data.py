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

from snn_shd.config import channel_ids_from_config, load_yaml, resolve_config, save_yaml, timesteps_from_preprocessing_config
from snn_shd.data import build_channel_map, build_pooled_channel_map, channel_scale_from_map, class_counts, ensure_unzipped, make_split_indices, preprocess_h5_to_dense
from snn_shd.io_utils import sha256_file
from snn_shd.logging_utils import setup_logging
from snn_shd.reproducibility import collect_environment, set_seed


def base_result(run_id, cfg, script, status="success", device="cpu"):
    return {
        "run": {
            "id": run_id,
            "script": script,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "hostname": socket.gethostname(),
        },
        "environment": collect_environment(device, Path.cwd()),
        "config_snapshot": cfg,
    }


def make_channel_mapping(pre: dict):
    mode = pre.get("channel_mapping", "select")
    if mode == "select":
        channel_ids = channel_ids_from_config(pre["channel_ids"])
        n_input_channels = int(pre.get("n_input_channels", len(channel_ids)))
        if n_input_channels != len(channel_ids):
            raise ValueError(f"preprocessing.n_input_channels={n_input_channels} does not match selected channel count {len(channel_ids)}.")
        return {
            "mode": mode,
            "channel_ids": channel_ids,
            "channel_map": build_channel_map(channel_ids),
            "channel_scale": np.ones(len(channel_ids), dtype=np.float32),
            "channel_scale_mode": "sum",
            "n_input_channels": n_input_channels,
        }
    if mode == "pool":
        pool_cfg = pre.get("channel_pooling", {})
        start = int(pool_cfg.get("start", 0))
        stop = int(pool_cfg.get("stop", 700))
        pool_size = int(pool_cfg.get("pool_size", pool_cfg.get("group_size", 10)))
        n_input_channels = int(np.ceil((stop - start) / pool_size))
        if "n_input_channels" in pre and int(pre["n_input_channels"]) != n_input_channels:
            raise ValueError(f"preprocessing.n_input_channels={pre['n_input_channels']} does not match pooled channel count {n_input_channels}.")
        channel_map = build_pooled_channel_map(start=start, stop=stop, pool_size=pool_size)
        scale_mode = pool_cfg.get("scale", "average")
        return {
            "mode": mode,
            "channel_ids": None,
            "channel_map": channel_map,
            "channel_scale": channel_scale_from_map(channel_map, n_input_channels, mode=scale_mode),
            "channel_scale_mode": scale_mode,
            "n_input_channels": n_input_channels,
            "channel_pooling": {"start": start, "stop": stop, "pool_size": pool_size, "scale": scale_mode},
        }
    raise ValueError(f"Unsupported preprocessing.channel_mapping: {mode!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    raw = load_yaml(args.config)
    cfg = resolve_config(raw, Path.cwd())
    run_id = cfg.get("run_id", f"preprocess_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out = cfg["outputs"]
    setup_logging(out["log_file"])
    result = base_result(run_id, cfg, Path(__file__).name)
    try:
        set_seed(int(cfg.get("split", {}).get("seed", 0)))
        pre = cfg["preprocessing"]
        data_cfg = cfg["data"]
        mapping = make_channel_mapping(pre)
        timesteps = timesteps_from_preprocessing_config(pre)
        train_file = ensure_unzipped(data_cfg["train_file"], data_cfg.get("allow_gzip_decompress", True))
        test_file = ensure_unzipped(data_cfg["test_file"], data_cfg.get("allow_gzip_decompress", True))
        result_dir = Path(out["result_dir"])
        result_dir.mkdir(parents=True, exist_ok=True)
        x_train_full, y_train_full = preprocess_h5_to_dense(
            train_file, result_dir / "shd_train_x.npy", result_dir / "shd_train_y.npy",
            channel_map=mapping["channel_map"], channel_scale=mapping["channel_scale"], timesteps=timesteps, sample_duration_s=float(pre["sample_duration_s"]),
            n_input_channels=mapping["n_input_channels"], binary_input=bool(pre.get("binary_input", True)),
            force=bool(pre.get("force_preprocess", False)),
        )
        x_test_full, y_test_full = preprocess_h5_to_dense(
            test_file, result_dir / "shd_test_x.npy", result_dir / "shd_test_y.npy",
            channel_map=mapping["channel_map"], channel_scale=mapping["channel_scale"], timesteps=timesteps, sample_duration_s=float(pre["sample_duration_s"]),
            n_input_channels=mapping["n_input_channels"], binary_input=bool(pre.get("binary_input", True)),
            force=bool(pre.get("force_preprocess", False)),
        )
        trn_idx, val_idx, tst_idx = make_split_indices(len(y_train_full), len(y_test_full), cfg["split"], y_train_full=y_train_full)
        np.save(result_dir / "train_indices.npy", trn_idx)
        np.save(result_dir / "val_indices.npy", val_idx)
        np.save(result_dir / "test_indices.npy", tst_idx)
        splits = {
            "x_train": np.asarray(x_train_full[trn_idx], dtype=np.float32),
            "y_train": np.asarray(y_train_full[trn_idx], dtype=np.int64),
            "x_val": np.asarray(x_train_full[val_idx], dtype=np.float32),
            "y_val": np.asarray(y_train_full[val_idx], dtype=np.int64),
            "x_test": np.asarray(x_test_full[tst_idx], dtype=np.float32),
            "y_test": np.asarray(y_test_full[tst_idx], dtype=np.int64),
        }
        artifacts = {}
        for name, arr in splits.items():
            path = result_dir / f"{name}.npy"
            np.save(path, arr)
            artifacts[name] = str(path)
        n_classes = int(max(np.max(y_train_full), np.max(y_test_full)) + 1)
        result.update({
            "data": {
                "train_file": str(train_file),
                "test_file": str(test_file),
                "train_file_sha256": sha256_file(train_file),
                "test_file_sha256": sha256_file(test_file),
            },
            "preprocessing": {
                **pre,
                "timesteps": timesteps,
                "n_input_channels": mapping["n_input_channels"],
                "channel_mapping": mapping["mode"],
                "channel_scale_mode": mapping["channel_scale_mode"],
                "channel_ids": mapping["channel_ids"],
                **({"channel_pooling": mapping["channel_pooling"]} if "channel_pooling" in mapping else {}),
            },
            "split": {
                **cfg["split"],
                "train_indices_path": str(result_dir / "train_indices.npy"),
                "val_indices_path": str(result_dir / "val_indices.npy"),
                "test_indices_path": str(result_dir / "test_indices.npy"),
            },
            "artifacts": {
                **artifacts,
                "shd_train_x": str(result_dir / "shd_train_x.npy"),
                "shd_train_y": str(result_dir / "shd_train_y.npy"),
                "shd_test_x": str(result_dir / "shd_test_x.npy"),
                "shd_test_y": str(result_dir / "shd_test_y.npy"),
                "log_file": out["log_file"],
            },
            "metrics": {},
            "stats": {
                "n_classes": n_classes,
                "class_counts_train": class_counts(splits["y_train"], n_classes),
                "class_counts_val": class_counts(splits["y_val"], n_classes),
                "class_counts_test": class_counts(splits["y_test"], n_classes),
                "input_shape_train": list(splits["x_train"].shape),
                "input_shape_val": list(splits["x_val"].shape),
                "input_shape_test": list(splits["x_test"].shape),
                "mean_spikes_per_sample_train": float(splits["x_train"].sum(axis=(1, 2)).mean()),
                "mean_spikes_per_sample_val": float(splits["x_val"].sum(axis=(1, 2)).mean()),
                "mean_spikes_per_sample_test": float(splits["x_test"].sum(axis=(1, 2)).mean()),
            },
        })
    except Exception as err:
        logging.exception("preprocess failed")
        result["run"]["status"] = "failed"
        result["error"] = {"type": type(err).__name__, "message": str(err)}
    save_yaml(result, out["result_yaml"])
    if result["run"]["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
