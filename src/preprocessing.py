"""Leakage-safe preprocessing (the core credibility anchor).

Order of operations enforced here and asserted in tests/test_leakage.py:

  1. Split FIRST (stratified 60/20/20, seeded) -- before any statistic is touched.
  2. Fit label-encoder, scaler, and ordinal-encoder on the TRAIN split only;
     transform val/test with the fitted objects.
  3. Resampling (SMOTE) is applied ONLY to the training split, AFTER the split.
  4. Split indices are persisted so every selector and model sees identical data.

Feature-selection statistics (MI, correlation) are computed downstream in
selection/* on the TRAIN arrays produced here -- never on val/test.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

PROCESSED_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed"
)


def _split_hash(cfg: dict, n_rows: int, seed: int) -> str:
    key = f"{cfg['data']['target_mode']}|{n_rows}|{cfg['data']['test_size']}|" \
          f"{cfg['data']['val_size']}|{seed}"
    return hashlib.md5(key.encode()).hexdigest()[:10]


def make_splits(X: pd.DataFrame, y: pd.Series, cfg: dict, seed: int,
                persist: bool = True) -> dict:
    """Stratified train/val/test split on positional indices (leakage step 1)."""
    data = cfg["data"]
    test_size = float(data["test_size"])
    val_size = float(data["val_size"])
    idx = np.arange(len(X))

    # Hold out TEST, then carve VAL out of the remainder.
    train_val_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=y.values
    )
    val_rel = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_rel, random_state=seed,
        stratify=y.values[train_val_idx],
    )

    splits = {
        "train_idx": np.sort(train_idx),
        "val_idx": np.sort(val_idx),
        "test_idx": np.sort(test_idx),
        "X_train": X.iloc[train_idx], "y_train": y.iloc[train_idx],
        "X_val": X.iloc[val_idx], "y_val": y.iloc[val_idx],
        "X_test": X.iloc[test_idx], "y_test": y.iloc[test_idx],
        "seed": seed,
    }

    if persist:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        h = _split_hash(cfg, len(X), seed)
        path = os.path.join(PROCESSED_DIR, f"split_seed{seed}_{h}.npz")
        np.savez(path, train_idx=splits["train_idx"], val_idx=splits["val_idx"],
                 test_idx=splits["test_idx"])
        splits["path"] = path
    return splits


class Preprocessor:
    """Fits encoders/scaler on TRAIN only; transforms any split with them.

    Attributes exposed for the leakage test:
        n_fit_rows_     -- rows seen by .fit (must equal len(train))
        feature_names_  -- column order of the produced arrays
        discrete_mask_  -- bool[d], True for (ordinal-encoded) categorical features
    """

    def __init__(self, scaler: str = "standard"):
        self.scaler_kind = scaler
        self.is_fitted_ = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "Preprocessor":
        self.feature_names_ = list(X_train.columns)
        self.cat_cols_ = [c for c in X_train.columns
                          if str(X_train[c].dtype) in ("category", "object")]
        self.num_cols_ = [c for c in X_train.columns if c not in self.cat_cols_]
        self.discrete_mask_ = np.array(
            [c in self.cat_cols_ for c in self.feature_names_], dtype=bool
        )
        # Column positions in feature_names_ order (the array column order).
        self.num_idx_ = np.where(~self.discrete_mask_)[0]
        self.cat_idx_ = np.where(self.discrete_mask_)[0]

        self.ordinal_ = None
        if self.cat_cols_:
            self.ordinal_ = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1,
                encoded_missing_value=-1,
            )
            self.ordinal_.fit(X_train[self.cat_cols_].astype(str))

        encoded = self._encode_frame(X_train)
        # Scale numeric columns only; categorical codes stay integer so that MI
        # can treat them as discrete and correlation stays meaningful.
        self.scaler_ = None
        if self.scaler_kind == "standard" and self.num_idx_.size:
            self.scaler_ = StandardScaler().fit(encoded[:, self.num_idx_])

        self.label_encoder_ = LabelEncoder().fit(y_train.astype(str).values)
        self.classes_ = list(self.label_encoder_.classes_)

        self.n_fit_rows_ = int(len(X_train))
        self.is_fitted_ = True
        return self

    def _encode_frame(self, X: pd.DataFrame) -> np.ndarray:
        df = X[self.feature_names_].copy()
        if self.cat_cols_:
            df[self.cat_cols_] = self.ordinal_.transform(
                df[self.cat_cols_].astype(str)
            )
        return df.to_numpy(dtype=np.float32)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Preprocessor.transform called before fit (leakage guard).")
        arr = self._encode_frame(X)
        if self.scaler_ is not None:
            arr[:, self.num_idx_] = self.scaler_.transform(arr[:, self.num_idx_])
        return arr.astype(np.float32)

    def transform_labels(self, y: pd.Series) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Preprocessor.transform_labels called before fit.")
        return self.label_encoder_.transform(y.astype(str).values)

    def fit_transform(self, X_train, y_train):
        self.fit(X_train, y_train)
        return self.transform(X_train), self.transform_labels(y_train)


def resample_train(X_tr: np.ndarray, y_tr: np.ndarray, cfg: dict,
                   seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE to the TRAIN split only (leakage step 3). No-op if disabled."""
    method = cfg["preprocess"].get("resample", "none")
    if method in (None, "none", False):
        return X_tr, y_tr
    if method == "smote":
        from imblearn.over_sampling import SMOTE
        from .utils import log

        # k must be < smallest class count in the TRAIN split.
        counts = np.bincount(y_tr)
        min_count = counts[counts > 0].min()
        k = min(int(cfg["preprocess"]["smote_k_neighbors"]), max(1, min_count - 1))
        log(f"SMOTE on train: k_neighbors={k} (min class count={min_count}).")
        sm = SMOTE(random_state=seed, k_neighbors=k)
        Xr, yr = sm.fit_resample(X_tr, y_tr)
        return Xr.astype(np.float32), yr
    raise ValueError(f"Unknown resample method: {method}")
