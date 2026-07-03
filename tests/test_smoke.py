"""Fast end-to-end smoke test: every selector -> train -> evaluate works.

Tiny params keep this quick while still exercising the QUBO solver, all classical
baselines, and the optional QIEA path on synthetic data.
"""
import numpy as np
import pytest

from src import synthetic
from src.config import load_config
from src.evaluate import evaluate_model
from src.preprocessing import Preprocessor, make_splits
from src.selection.common import shared_stats
from src.selection.registry import get_selector
from src.train import train_classifier

SELECTORS = ["all_features", "mi_topk", "model_topk", "rfe", "ga", "pso",
             "qubo", "qiea"]


@pytest.fixture(scope="module")
def prepared():
    cfg = load_config(overrides=[
        "model.xgboost.n_estimators=40", "model.xgboost.max_depth=3",
        "model.xgboost.early_stopping_rounds=8",
        "selection.qubo.num_reads=10", "selection.qubo.num_sweeps=100",
        "selection.ga.population=8", "selection.ga.generations=4",
        "selection.pso.particles=8", "selection.pso.iterations=4",
        "selection.qiea.enabled=true", "selection.qiea.population=8",
        "selection.qiea.generations=4",
    ])
    df = synthetic.make_synthetic(n_rows=2000, seed=0)
    y = df["Attack_type"].astype(str).reset_index(drop=True)
    X = df.drop(columns=["Attack_type", "Attack_label"]).reset_index(drop=True)
    s = make_splits(X, y, cfg, seed=0, persist=False)
    pre = Preprocessor(cfg["preprocess"]["scaler"]).fit(s["X_train"], s["y_train"])
    arrays = (
        pre.transform(s["X_train"]), pre.transform_labels(s["y_train"]),
        pre.transform(s["X_val"]), pre.transform_labels(s["y_val"]),
        pre.transform(s["X_test"]), pre.transform_labels(s["y_test"]),
    )
    shared = shared_stats(arrays[0], arrays[1], pre.discrete_mask_, cfg, 0)
    return cfg, pre, arrays, shared


@pytest.mark.parametrize("name", SELECTORS)
def test_selector_end_to_end(name, prepared):
    cfg, pre, arrays, shared = prepared
    X_tr, y_tr, X_val, y_val, X_te, y_te = arrays
    d = X_tr.shape[1]
    k = 5
    rng = np.random.default_rng(0)

    mask, info = get_selector(name)(X_tr, y_tr, X_val, y_val, k, cfg, rng,
                                    discrete_mask=pre.discrete_mask_, shared=shared)
    assert mask.dtype == bool and mask.size == d
    expected = d if name == "all_features" else k
    assert int(mask.sum()) == expected

    model, _ = train_classifier(cfg, len(pre.classes_), 0, X_tr, y_tr,
                                X_val, y_val, mask)
    ev = evaluate_model(model, X_te[:, mask], y_te, len(pre.classes_), pre.classes_)
    assert 0.0 <= ev["metrics"]["macro_f1"] <= 1.0


def test_qubo_solver_reports_backend(prepared):
    cfg, pre, arrays, shared = prepared
    X_tr, y_tr, X_val, y_val, X_te, y_te = arrays
    rng = np.random.default_rng(0)
    _, info = get_selector("qubo")(X_tr, y_tr, X_val, y_val, 5, cfg, rng,
                                   discrete_mask=pre.discrete_mask_, shared=shared)
    assert info["solver"] in {"dwave-samplers", "neal", "numpy-sa"}
    assert "energy" in info
