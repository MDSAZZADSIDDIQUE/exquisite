"""Shared building blocks for feature selectors.

All statistics here are computed on the TRAIN arrays handed in by the caller.
Selectors never see val/test except as a held-out scoring signal (wrapper
methods score a proxy model on val) -- consistent with the leakage protocol.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier


def normalize_01(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(arr, dtype=float), nan=0.0)
    rng = arr.max() - arr.min()
    if rng <= 0:
        return np.zeros_like(arr)
    return (arr - arr.min()) / rng


def compute_relevance(X_tr: np.ndarray, y_tr: np.ndarray,
                      discrete_mask: np.ndarray | None, seed: int) -> np.ndarray:
    """Relevance R_i = mutual information between feature i and the label (train)."""
    discrete = discrete_mask if discrete_mask is not None else "auto"
    mi = mutual_info_classif(X_tr, y_tr, discrete_features=discrete,
                             random_state=seed)
    return np.asarray(mi, dtype=float)


def compute_model_relevance(X_tr: np.ndarray, y_tr: np.ndarray, kind: str,
                            seed: int) -> np.ndarray:
    """Interaction-aware relevance: feature importances from a model fit on TRAIN.

    Univariate MI misses the feature interactions trees exploit; importances from
    a RandomForest/XGBoost capture them. Computed on the train split only (a
    feature-selection statistic, exactly like MI -> leakage-safe).
    """
    if kind == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                          tree_method="hist", n_jobs=-1, random_state=seed,
                          verbosity=0)
    else:  # random forest (default)
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    m.fit(X_tr, y_tr)
    return np.asarray(m.feature_importances_, dtype=float)


def _binize(col: np.ndarray, n_bins: int) -> np.ndarray:
    u = np.unique(col)
    if u.size <= n_bins:
        return np.searchsorted(u, col)
    qs = np.quantile(col, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.digitize(col, qs)


def compute_redundancy_complementarity(X_tr: np.ndarray, y_tr: np.ndarray,
                                       n_bins: int = 8, cap: int = 8000,
                                       seed: int = 0) -> np.ndarray:
    """Label-aware redundancy: shared *label* information between feature pairs.

    Q_ij = max(0, MI(i;y) + MI(j;y) - MI({i,j};y)). This is zero when two features
    are complementary/synergistic for the label (even if highly correlated) and
    positive only when they carry overlapping label information -- fixing classic
    mRMR's habit of discarding correlated-but-jointly-useful features.
    """
    from sklearn.metrics import mutual_info_score

    rng = np.random.default_rng(seed)
    if X_tr.shape[0] > cap:
        idx = rng.choice(X_tr.shape[0], cap, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    d = X_tr.shape[1]
    B = np.column_stack([_binize(X_tr[:, i], n_bins) for i in range(d)])
    mi_y = np.array([mutual_info_score(B[:, i], y_tr) for i in range(d)])

    Q = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            joint = B[:, i] * (B[:, j].max() + 1) + B[:, j]
            shared = mi_y[i] + mi_y[j] - mutual_info_score(joint, y_tr)
            Q[i, j] = Q[j, i] = max(0.0, shared)
    return Q


def compute_redundancy(X_tr: np.ndarray, method: str = "pearson") -> np.ndarray:
    """Redundancy Q_ij = |correlation(i, j)| over the train split, diag = 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "spearman":
            from scipy.stats import rankdata
            ranked = np.apply_along_axis(rankdata, 0, X_tr)
            corr = np.corrcoef(ranked, rowvar=False)
        else:
            corr = np.corrcoef(X_tr, rowvar=False)  # constant cols -> NaN, zeroed below
    corr = np.nan_to_num(np.abs(corr), nan=0.0)
    np.fill_diagonal(corr, 0.0)
    return corr


def needs_model_relevance(cfg: dict) -> bool:
    src = cfg["selection"]["qubo"].get("relevance_source", "mi")
    return src in ("model", "hybrid") or "model_topk" in cfg["selection"].get("methods", [])


def shared_stats(X_tr: np.ndarray, y_tr: np.ndarray, discrete_mask, cfg: dict,
                 seed: int) -> dict:
    """Precompute MI + correlation (+ model importance) once per seed; reuse across k."""
    red_method = cfg["selection"]["qubo"].get("redundancy", "pearson")
    if red_method == "complementarity":
        redundancy = compute_redundancy_complementarity(X_tr, y_tr, seed=seed)
    else:
        redundancy = compute_redundancy(X_tr, red_method)
    stats = {
        "relevance": compute_relevance(X_tr, y_tr, discrete_mask, seed),
        "redundancy": redundancy,
    }
    if needs_model_relevance(cfg):
        stats["relevance_model"] = compute_model_relevance(
            X_tr, y_tr, cfg["selection"]["qubo"].get("relevance_model", "rf"), seed)
    return stats


def resolve_relevance(shared: dict, source: str) -> np.ndarray:
    """Pick the QUBO linear coefficients: mi | model | hybrid (normalised sum)."""
    if source == "model":
        return shared["relevance_model"]
    if source == "hybrid":
        return normalize_01(shared["relevance"]) + normalize_01(shared["relevance_model"])
    return shared["relevance"]


def _build_proxy(cfg: dict, seed: int):
    proxy = cfg["selection"].get("proxy", {})
    kind = proxy.get("model", "logreg")
    if kind == "tree":
        return DecisionTreeClassifier(max_depth=8, random_state=seed)
    return LogisticRegression(max_iter=int(proxy.get("max_iter", 200)),
                              random_state=seed, n_jobs=1)


def proxy_fitness(X_tr, y_tr, X_val, y_val, mask: np.ndarray, cfg: dict,
                  seed: int) -> float:
    """Macro-F1 of a fast proxy classifier trained on the selected features.

    The proxy is intentionally cheap (loose convergence is fine), so we silence
    its ConvergenceWarning to keep wrapper-selector output readable.
    """
    if mask.sum() == 0:
        return -1.0
    import warnings
    from sklearn.exceptions import ConvergenceWarning

    clf = _build_proxy(cfg, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X_tr[:, mask], y_tr)
    pred = clf.predict(X_val[:, mask])
    return float(f1_score(y_val, pred, average="macro"))


def subsample_for_proxy(X: np.ndarray, y: np.ndarray, cap: int, seed: int):
    """Stratified subsample used to keep wrapper-selector fitness evaluation fast.

    GA/PSO/QIEA evaluate a cheap proxy classifier hundreds of times; a few
    thousand stratified rows rank candidate subsets just as well as the full
    train split at a fraction of the cost.
    """
    if not cap or X.shape[0] <= cap:
        return X, y
    from sklearn.model_selection import train_test_split
    idx = np.arange(X.shape[0])
    keep, _ = train_test_split(idx, train_size=int(cap), random_state=seed,
                               stratify=y)
    return X[keep], y[keep]


def proxy_cap(cfg: dict) -> int:
    return int(cfg["selection"].get("proxy", {}).get("max_samples", 0) or 0)


def enforce_cardinality(mask: np.ndarray, k: int, score: np.ndarray) -> np.ndarray:
    """Trim/pad a boolean mask to exactly k features, ranked by ``score`` (desc)."""
    mask = mask.astype(bool).copy()
    d = mask.size
    k = int(min(max(k, 1), d))
    selected = np.where(mask)[0]
    if selected.size > k:
        keep = selected[np.argsort(score[selected])[::-1][:k]]
        new = np.zeros(d, dtype=bool)
        new[keep] = True
        return new
    if selected.size < k:
        unselected = np.where(~mask)[0]
        add = unselected[np.argsort(score[unselected])[::-1][:k - selected.size]]
        mask[add] = True
    return mask
