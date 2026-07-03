"""Train a classifier on a given feature subset and split."""
from __future__ import annotations

import time

import numpy as np

from .models import build_model, is_xgb


def subset(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return X[:, mask]


def train_classifier(cfg: dict, n_classes: int, seed: int,
                     X_tr, y_tr, X_val, y_val, mask: np.ndarray,
                     name: str | None = None):
    """Fit a model on mask-selected features. Returns (model, train_time_s)."""
    model = build_model(cfg, n_classes, seed, name=name)
    Xt, Xv = subset(X_tr, mask), subset(X_val, mask)

    start = time.perf_counter()
    if is_xgb(model):
        model.fit(Xt, y_tr, eval_set=[(Xv, y_val)], verbose=False)
    else:
        model.fit(Xt, y_tr)
    train_time = time.perf_counter() - start
    return model, train_time
