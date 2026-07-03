"""Classifier factory.

Primary: XGBoost (CPU `hist`), seeded and deterministic, multiclass softprob or
binary logistic. Optional: a small sklearn MLP for a deep-but-lightweight row
(no torch dependency, so it stays comfortable on a 4 GB GPU machine / CPU).
"""
from __future__ import annotations


def is_xgb(model) -> bool:
    return type(model).__name__.startswith("XGB")


def build_xgb(cfg: dict, n_classes: int, seed: int):
    from xgboost import XGBClassifier

    p = cfg["model"]["xgboost"]
    params = dict(
        n_estimators=int(p["n_estimators"]),
        max_depth=int(p["max_depth"]),
        learning_rate=float(p["learning_rate"]),
        subsample=float(p["subsample"]),
        colsample_bytree=float(p["colsample_bytree"]),
        reg_lambda=float(p.get("reg_lambda", 1.0)),
        tree_method=p.get("tree_method", "hist"),
        n_jobs=int(p.get("n_jobs", -1)),
        random_state=seed,
        early_stopping_rounds=int(p.get("early_stopping_rounds", 30)),
        verbosity=0,
    )
    if n_classes > 2:
        params.update(objective="multi:softprob", eval_metric="mlogloss")
    else:
        params.update(objective="binary:logistic", eval_metric="logloss")
    return XGBClassifier(**params)


def build_mlp(cfg: dict, seed: int):
    from sklearn.neural_network import MLPClassifier

    p = cfg["model"]["mlp"]
    return MLPClassifier(
        hidden_layer_sizes=tuple(p["hidden_layer_sizes"]),
        alpha=float(p.get("alpha", 1e-4)),
        max_iter=int(p.get("max_iter", 150)),
        early_stopping=True,
        n_iter_no_change=10,
        random_state=seed,
    )


def build_model(cfg: dict, n_classes: int, seed: int, name: str | None = None):
    name = name or cfg["model"]["name"]
    if name == "xgboost":
        return build_xgb(cfg, n_classes, seed)
    if name == "mlp":
        return build_mlp(cfg, seed)
    raise ValueError(f"Unknown model '{name}'")
