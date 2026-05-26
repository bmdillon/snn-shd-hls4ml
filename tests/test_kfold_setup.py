from __future__ import annotations

import numpy as np

from snn_shd.data import make_split_indices


def test_stratified_kfold_indices_cover_validation_once():
    y = np.repeat(np.arange(4), 10)
    seen = []
    for fold in range(5):
        trn_idx, val_idx, tst_idx = make_split_indices(
            len(y),
            7,
            {
                "mode": "kfold",
                "n_folds": 5,
                "fold_index": fold,
                "seed": 3,
                "stratified": True,
                "shuffle_train": True,
                "shuffle_test": False,
            },
            y_train_full=y,
        )
        assert not set(trn_idx).intersection(set(val_idx))
        assert len(tst_idx) == 7
        assert np.bincount(y[val_idx], minlength=4).tolist() == [2, 2, 2, 2]
        seen.extend(val_idx.tolist())
    assert sorted(seen) == list(range(len(y)))
