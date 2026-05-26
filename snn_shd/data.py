from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import h5py
import numpy as np


def ensure_unzipped(h5_path: str | Path, allow_gzip_decompress: bool = True) -> Path:
    h5_path = Path(h5_path)
    if h5_path.exists():
        return h5_path
    gz_path = Path(str(h5_path) + ".gz")
    if not allow_gzip_decompress or not gz_path.exists():
        raise FileNotFoundError(f"Could not find {h5_path} or allowed sibling {gz_path}.")
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(gz_path, "rb") as f_in, h5_path.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return h5_path


def build_channel_map(channel_ids: list[int] | np.ndarray, n_total_channels: int = 700) -> np.ndarray:
    channel_ids = np.asarray(channel_ids, dtype=np.int64)
    ch_map = -np.ones(n_total_channels, dtype=np.int64)
    ch_map[channel_ids] = np.arange(len(channel_ids), dtype=np.int64)
    return ch_map


def build_pooled_channel_map(start: int = 0, stop: int = 700, pool_size: int = 10, n_total_channels: int = 700) -> np.ndarray:
    if pool_size <= 0:
        raise ValueError("pool_size must be positive.")
    if stop <= start:
        raise ValueError("stop must be greater than start for pooled channel mapping.")
    n_input_channels = int(np.ceil((stop - start) / pool_size))
    ch_map = -np.ones(n_total_channels, dtype=np.int64)
    units = np.arange(start, min(stop, n_total_channels), dtype=np.int64)
    ch_map[units] = (units - start) // pool_size
    if int(ch_map.max(initial=-1)) >= n_input_channels:
        raise RuntimeError("pooled channel map produced an out-of-range index.")
    return ch_map


def channel_scale_from_map(channel_map: np.ndarray, n_input_channels: int, mode: str = "sum") -> np.ndarray:
    if mode == "sum":
        return np.ones(n_input_channels, dtype=np.float32)
    if mode != "average":
        raise ValueError(f"Unsupported channel scale mode: {mode!r}.")
    valid = channel_map >= 0
    counts = np.bincount(channel_map[valid], minlength=n_input_channels).astype(np.float32)
    if np.any(counts <= 0):
        raise ValueError("Cannot average pooled channels with empty output groups.")
    return 1.0 / counts


def dense_one_sample(times, units, channel_map, timesteps: int, sample_duration_s: float, n_input_channels: int, binary_input: bool, channel_scale=None):
    times = np.asarray(times, dtype=np.float32)
    units = np.asarray(units, dtype=np.int64)
    valid = (units >= 0) & (units < len(channel_map))
    times, units = times[valid], units[valid]
    reduced = channel_map[units]
    keep = reduced >= 0
    if not np.any(keep):
        return np.zeros((timesteps, n_input_channels), dtype=np.float32)
    times, reduced = times[keep], reduced[keep]
    if times.size and np.nanmax(times) > 10.0 * sample_duration_s:
        times = times / 1000.0
    bins = np.floor(times / sample_duration_s * timesteps).astype(np.int64)
    keep = (bins >= 0) & (bins < timesteps)
    bins, units, reduced = bins[keep], units[keep], reduced[keep]
    x = np.zeros((timesteps, n_input_channels), dtype=np.float32)
    if channel_scale is None:
        channel_scale = np.ones(n_input_channels, dtype=np.float32)
    channel_scale = np.asarray(channel_scale, dtype=np.float32)
    if binary_input:
        if bins.size:
            unique = np.unique(np.stack([bins, units], axis=1), axis=0)
            unique_bins = unique[:, 0]
            unique_reduced = channel_map[unique[:, 1]]
            np.add.at(x, (unique_bins, unique_reduced), channel_scale[unique_reduced])
        np.minimum(x, 1.0, out=x)
    else:
        np.add.at(x, (bins, reduced), channel_scale[reduced])
    return x


def preprocess_h5_to_dense(h5_path: str | Path, x_path: str | Path, y_path: str | Path, *, channel_ids=None, channel_map=None, channel_scale=None, timesteps, sample_duration_s, n_input_channels, binary_input, force=False):
    x_path, y_path = Path(x_path), Path(y_path)
    if x_path.exists() and y_path.exists() and not force:
        return np.load(x_path, mmap_mode="r"), np.load(y_path, mmap_mode="r")
    x_path.parent.mkdir(parents=True, exist_ok=True)
    y_path.parent.mkdir(parents=True, exist_ok=True)
    if channel_map is None:
        if channel_ids is None:
            raise ValueError("Either channel_ids or channel_map must be provided.")
        channel_map = build_channel_map(channel_ids)
    channel_map = np.asarray(channel_map, dtype=np.int64)
    if channel_scale is None:
        channel_scale = np.ones(n_input_channels, dtype=np.float32)
    channel_scale = np.asarray(channel_scale, dtype=np.float32)
    with h5py.File(h5_path, "r") as f:
        labels = np.asarray(f["labels"][:], dtype=np.int64)
        times_ds, units_ds = f["spikes"]["times"], f["spikes"]["units"]
        x_mm = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=(len(labels), timesteps, n_input_channels))
        for i in range(len(labels)):
            x_mm[i] = dense_one_sample(times_ds[i], units_ds[i], channel_map, timesteps, sample_duration_s, n_input_channels, binary_input, channel_scale)
        x_mm.flush()
        np.save(y_path, labels)
    return np.load(x_path, mmap_mode="r"), np.load(y_path, mmap_mode="r")


def _kfold_indices(n_items: int, *, n_folds: int, fold_index: int, seed: int, shuffle: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_items) if shuffle else np.arange(n_items)
    folds = np.array_split(indices, n_folds)
    val_idx = np.asarray(folds[fold_index], dtype=np.int64)
    train_parts = [fold for i, fold in enumerate(folds) if i != fold_index]
    trn_idx = np.concatenate(train_parts).astype(np.int64) if train_parts else np.empty(0, dtype=np.int64)
    return trn_idx, val_idx


def _stratified_kfold_indices(y: np.ndarray, *, n_folds: int, fold_index: int, seed: int, shuffle: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    per_fold: list[list[np.ndarray]] = [[] for _ in range(n_folds)]
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        if shuffle:
            cls_idx = rng.permutation(cls_idx)
        for i, part in enumerate(np.array_split(cls_idx, n_folds)):
            per_fold[i].append(part)
    fold_arrays = [np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64) for parts in per_fold]
    val_idx = fold_arrays[fold_index]
    train_parts = [fold for i, fold in enumerate(fold_arrays) if i != fold_index]
    trn_idx = np.concatenate(train_parts).astype(np.int64) if train_parts else np.empty(0, dtype=np.int64)
    if shuffle:
        val_idx = rng.permutation(val_idx)
        trn_idx = rng.permutation(trn_idx)
    return trn_idx, val_idx


def make_split_indices(n_train_full: int, n_test_full: int, cfg: dict, y_train_full=None):
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    if cfg.get("mode", "holdout") == "kfold":
        n_folds = int(cfg["n_folds"])
        fold_index = int(cfg["fold_index"])
        if n_folds < 2:
            raise ValueError("split.n_folds must be at least 2 for kfold mode.")
        if not 0 <= fold_index < n_folds:
            raise ValueError(f"split.fold_index={fold_index} is outside [0, {n_folds}).")
        if cfg.get("stratified", True):
            if y_train_full is None:
                raise ValueError("Stratified k-fold splitting requires y_train_full.")
            trn_idx, val_idx = _stratified_kfold_indices(
                np.asarray(y_train_full),
                n_folds=n_folds,
                fold_index=fold_index,
                seed=int(cfg.get("seed", 0)),
                shuffle=cfg.get("shuffle_train", True),
            )
        else:
            trn_idx, val_idx = _kfold_indices(
                n_train_full,
                n_folds=n_folds,
                fold_index=fold_index,
                seed=int(cfg.get("seed", 0)),
                shuffle=cfg.get("shuffle_train", True),
            )
        test_perm = rng.permutation(n_test_full) if cfg.get("shuffle_test", True) else np.arange(n_test_full)
        tst_idx = test_perm[: min(int(cfg.get("n_test", n_test_full)), len(test_perm))]
        return trn_idx, val_idx, tst_idx
    train_perm = rng.permutation(n_train_full) if cfg.get("shuffle_train", True) else np.arange(n_train_full)
    val_count = min(int(cfg.get("n_val", 1000)), len(train_perm))
    trn_count = min(int(cfg.get("n_train", len(train_perm) - val_count)), len(train_perm) - val_count)
    val_idx = train_perm[:val_count]
    trn_idx = train_perm[val_count:val_count + trn_count]
    test_perm = rng.permutation(n_test_full) if cfg.get("shuffle_test", True) else np.arange(n_test_full)
    tst_idx = test_perm[: min(int(cfg.get("n_test", n_test_full)), len(test_perm))]
    return trn_idx, val_idx, tst_idx


def class_counts(y, n_classes: int):
    return np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).astype(int).tolist()
