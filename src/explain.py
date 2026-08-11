"""SHAP explainability + the selected-vs-SHAP alignment analysis.

The alignment figure is what substantiates "Explainable" in EXQUISITE: rank the
FULL feature set by SHAP importance, then show the QUBO-selected subset overlaps
heavily with the top-SHAP features (overlap@k, Jaccard, rank correlation).

`shap` is imported lazily so the Phase-2 core pipeline runs without it.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
# Embed TrueType (Type 42) fonts so SHAP/beeswarm PDFs pass IEEE PDF eXpress
# (Type 3 fonts are rejected). Must be set before pyplot draws anything.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

from .utils import save_json


def _reduce_to_importance(shap_values) -> np.ndarray:
    """Collapse SHAP output (list / 2D / 3D) to per-feature mean |SHAP|."""
    if isinstance(shap_values, list):
        return np.mean([np.abs(s).mean(axis=0) for s in shap_values], axis=0)
    sv = np.asarray(shap_values)
    if sv.ndim == 3:                      # (n_samples, n_features, n_classes)
        return np.abs(sv).mean(axis=(0, 2))
    return np.abs(sv).mean(axis=0)        # (n_samples, n_features)


def _per_class_importance(shap_values, feature_names, class_names) -> dict:
    out = {}
    if isinstance(shap_values, list):
        for c, name in enumerate(class_names[: len(shap_values)]):
            imp = np.abs(shap_values[c]).mean(axis=0)
            out[name] = {feature_names[i]: float(imp[i]) for i in range(len(imp))}
    else:
        sv = np.asarray(shap_values)
        if sv.ndim == 3:
            for c, name in enumerate(class_names[: sv.shape[2]]):
                imp = np.abs(sv[:, :, c]).mean(axis=0)
                out[name] = {feature_names[i]: float(imp[i]) for i in range(len(imp))}
        else:
            imp = np.abs(sv).mean(axis=0)
            out["overall"] = {feature_names[i]: float(imp[i]) for i in range(len(imp))}
    return out


def _xgb_shap_values(model, X_sample):
    """SHAP values via XGBoost's native pred_contribs.

    This bypasses shap's own model loader, which is brittle across XGBoost
    versions (e.g. it fails to parse the vector base_score of XGBoost 3.2).
    Returns the shap library's expected format: a list per class (multiclass)
    or a 2D array (binary), with the bias column dropped.
    """
    import xgboost as xgb

    contribs = np.asarray(model.get_booster().predict(
        xgb.DMatrix(X_sample), pred_contribs=True))
    if contribs.ndim == 3:                       # (n, n_classes, n_features + 1)
        return [contribs[:, c, :-1] for c in range(contribs.shape[1])]
    return contribs[:, :-1]                      # (n, n_features + 1) -> drop bias


def compute_shap(model, X_sample, feature_names):
    """Return (shap_values, per_feature_importance) for a tree model."""
    if type(model).__name__.startswith("XGB"):
        shap_values = _xgb_shap_values(model, X_sample)
    else:
        import shap
        shap_values = shap.TreeExplainer(model).shap_values(X_sample)
    return shap_values, _reduce_to_importance(shap_values)


def save_beeswarm(shap_values, X_sample, feature_names, base_path, formats, dpi,
                  class_names=None):
    import shap
    try:
        plt.figure()
        kwargs = dict(show=False, max_display=min(20, len(feature_names)))
        # For a multiclass model shap returns one array per class; label the
        # legend with the real attack names instead of "Class 0..14".
        if class_names is not None and isinstance(shap_values, list):
            kwargs["class_names"] = list(class_names)
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                          **kwargs)
        plt.title("EXQUISITE — SHAP importance (winning feature subset)")
        plt.tight_layout()
        for fmt in formats:
            plt.savefig(f"{base_path}.{fmt}", dpi=dpi, bbox_inches="tight")
        plt.close("all")
    except Exception as exc:  # robust fallback: plain importance bar
        plt.close("all")
        imp = _reduce_to_importance(shap_values)
        _bar(feature_names, imp, "SHAP mean|value| (fallback)", base_path, formats, dpi)
        return str(exc)
    return None


def _bar(names, values, title, base_path, formats, dpi):
    order = np.argsort(values)[::-1][:20]
    plt.figure(figsize=(8, 6))
    plt.barh([names[i] for i in order][::-1], [values[i] for i in order][::-1],
             color="#4C72B0")
    plt.xlabel("mean |SHAP value|")
    plt.title(title)
    plt.tight_layout()
    for fmt in formats:
        plt.savefig(f"{base_path}.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close("all")


def alignment(full_importance, full_feature_names, selected_feature_names,
              top_k) -> dict:
    """Overlap between top-SHAP features (full set) and the selected subset."""
    order = np.argsort(full_importance)[::-1]
    ranked = [full_feature_names[i] for i in order]
    top_set = set(ranked[:top_k])
    selected = set(selected_feature_names)

    inter = top_set & selected
    union = top_set | selected
    overlap_at_k = len(inter) / max(1, top_k)
    jaccard = len(inter) / max(1, len(union))

    # Spearman between SHAP importance and the 0/1 selection indicator.
    from scipy.stats import spearmanr
    indicator = np.array([1.0 if f in selected else 0.0 for f in full_feature_names])
    rho, _ = spearmanr(full_importance, indicator)

    return {
        "top_k": int(top_k),
        "n_selected": len(selected),
        "overlap_at_k": float(overlap_at_k),
        "jaccard": float(jaccard),
        "spearman_importance_vs_selection": float(np.nan_to_num(rho)),
        "top_shap_features": ranked[:top_k],
        "selected_in_top_k": sorted(inter),
        "selected_not_in_top_k": sorted(selected - top_set),
    }


def explain_run(out_dir, cfg, winner_model, X_sel_sample, selected_feature_names,
                class_names, full_model, X_full_sample, full_feature_names) -> dict:
    """Full explainability pass on the winning configuration."""
    fig_dir = os.path.join(out_dir, "figures")
    formats = cfg["plots"]["formats"]
    dpi = cfg["plots"]["dpi"]

    # SHAP on the winning (selected-feature) model.
    sv_sel, _ = compute_shap(winner_model, X_sel_sample, selected_feature_names)
    beeswarm_err = save_beeswarm(sv_sel, X_sel_sample, selected_feature_names,
                                 os.path.join(fig_dir, "shap_beeswarm"), formats, dpi,
                                 class_names=class_names)
    per_class = _per_class_importance(sv_sel, selected_feature_names, class_names)
    save_json(per_class, os.path.join(out_dir, "shap_per_class.json"))

    # SHAP on the FULL-feature model -> ranking for the alignment analysis.
    _, full_importance = compute_shap(full_model, X_full_sample, full_feature_names)
    align = alignment(full_importance, full_feature_names, selected_feature_names,
                      int(cfg["explain"]["top_k_overlap"]))
    align["full_importance"] = {full_feature_names[i]: float(full_importance[i])
                                for i in range(len(full_feature_names))}
    save_json(align, os.path.join(out_dir, "shap_alignment.json"))

    return {"alignment": align, "per_class": per_class,
            "beeswarm_error": beeswarm_err}
