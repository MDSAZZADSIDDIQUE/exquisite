"""Held-out test-split evaluation.

Headline: macro-F1. Also per-class F1, macro precision/recall, accuracy, ROC-AUC
(binary or one-vs-rest macro), and the confusion matrix.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def evaluate_model(model, X_te: np.ndarray, y_te: np.ndarray, n_classes: int,
                   class_names: list[str] | None = None) -> dict:
    pred = model.predict(X_te)
    try:
        proba = model.predict_proba(X_te)
    except Exception:
        proba = None

    per_class = f1_score(y_te, pred, average=None,
                         labels=list(range(n_classes)), zero_division=0)
    names = class_names or [str(i) for i in range(n_classes)]

    metrics = {
        "macro_f1": float(f1_score(y_te, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_te, pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_te, pred)),
        "precision_macro": float(precision_score(y_te, pred, average="macro",
                                                 zero_division=0)),
        "recall_macro": float(recall_score(y_te, pred, average="macro",
                                           zero_division=0)),
        "per_class_f1": {names[i]: float(per_class[i]) for i in range(len(per_class))},
    }

    metrics["roc_auc"] = _safe_roc_auc(y_te, proba, n_classes)

    cm = confusion_matrix(y_te, pred, labels=list(range(n_classes)))
    return {"metrics": metrics, "confusion_matrix": cm, "class_names": names}


def _safe_roc_auc(y_te, proba, n_classes) -> float | None:
    if proba is None:
        return None
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_te, proba[:, 1]))
        return float(roc_auc_score(y_te, proba, multi_class="ovr",
                                   average="macro", labels=list(range(n_classes))))
    except Exception:
        return None
