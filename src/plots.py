"""Publication figures for EXQUISITE (300 dpi raster + vector PDF).

  1. Pareto frontier   -- macro-F1 vs #features (the money figure)
  2. F1 vs latency     -- the edge-deployability story
  3. Confusion matrix  -- winning configuration
  4. Selected-vs-SHAP  -- overlap of selected subset with top-SHAP features
  (SHAP beeswarm is produced in explain.py.)
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
# Embed TrueType (Type 42) fonts in PDF/PS output. IEEE PDF eXpress rejects the
# Type 3 (bitmap) fonts matplotlib emits by default; Type 42 keeps text as
# selectable, embedded outlines so figures pass the Xplore font check.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
_HIGHLIGHT = {"qubo", "qiea"}


def _save(base_path: str, formats, dpi):
    for fmt in formats:
        plt.savefig(f"{base_path}.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close("all")


def _agg(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per (selector, k)."""
    cols = [c for c in ["macro_f1", "n_features", "latency_ms_per_flow",
                        "model_size_mb", "single_flow_ms_mean"] if c in df.columns]
    return (df.groupby(["selector", "k"], as_index=False)[cols].mean())


def _pareto_front(points: np.ndarray) -> np.ndarray:
    """Return non-dominated points (min features, max F1), sorted by features."""
    n = len(points)
    keep = []
    for i in range(n):
        dominated = any(
            (points[j, 0] <= points[i, 0] and points[j, 1] >= points[i, 1]
             and (points[j, 0] < points[i, 0] or points[j, 1] > points[i, 1]))
            for j in range(n) if j != i)
        if not dominated:
            keep.append(points[i])
    front = np.array(keep)
    return front[np.argsort(front[:, 0])] if len(front) else front


def pareto_frontier(df, out_dir, cfg):
    agg = _agg(df)
    formats, dpi = cfg["plots"]["formats"], cfg["plots"]["dpi"]
    plt.figure(figsize=(8, 6))

    for i, sel in enumerate(sorted(agg["selector"].unique())):
        sub = agg[agg["selector"] == sel].sort_values("n_features")
        emph = sel in _HIGHLIGHT
        plt.plot(sub["n_features"], sub["macro_f1"],
                 marker=_MARKERS[i % len(_MARKERS)],
                 linewidth=2.4 if emph else 1.2,
                 markersize=9 if emph else 6,
                 zorder=5 if emph else 3,
                 label=sel + (" (quantum-inspired)" if emph else ""))

    pts = agg[["n_features", "macro_f1"]].to_numpy()
    front = _pareto_front(pts)
    if len(front) > 1:
        plt.plot(front[:, 0], front[:, 1], "k--", linewidth=1.0, alpha=0.6,
                 zorder=2, label="Pareto frontier")

    plt.xlabel("# features selected")
    plt.ylabel("macro-F1 (test)")
    plt.title("EXQUISITE — accuracy vs. feature budget")
    plt.legend(fontsize=8, loc="lower right")
    plt.grid(alpha=0.3)
    _save(os.path.join(out_dir, "figures", "pareto_frontier"), formats, dpi)


def f1_vs_latency(df, out_dir, cfg):
    if "latency_ms_per_flow" not in df.columns:
        return
    agg = _agg(df)
    formats, dpi = cfg["plots"]["formats"], cfg["plots"]["dpi"]
    plt.figure(figsize=(8, 6))
    for i, sel in enumerate(sorted(agg["selector"].unique())):
        sub = agg[agg["selector"] == sel]
        emph = sel in _HIGHLIGHT
        plt.scatter(sub["latency_ms_per_flow"], sub["macro_f1"],
                    marker=_MARKERS[i % len(_MARKERS)],
                    s=110 if emph else 55, zorder=5 if emph else 3,
                    edgecolors="k" if emph else "none", linewidths=0.6,
                    label=sel)
    plt.xlabel("inference latency (ms / flow, batched)")
    plt.ylabel("macro-F1 (test)")
    plt.title("EXQUISITE — accuracy vs. inference latency")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    _save(os.path.join(out_dir, "figures", "f1_vs_latency"), formats, dpi)


def confusion_matrix_plot(cm: np.ndarray, labels, out_dir, cfg, title=None):
    formats, dpi = cfg["plots"]["formats"], cfg["plots"]["dpi"]
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    plt.figure(figsize=(max(6, len(labels) * 0.7), max(5, len(labels) * 0.6)))
    plt.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04, label="row-normalised")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    plt.yticks(range(len(labels)), labels, fontsize=8)
    thresh = 0.5
    for r in range(len(labels)):
        for c in range(len(labels)):
            if norm[r, c] > 0.01:
                plt.text(c, r, f"{norm[r, c]:.2f}", ha="center", va="center",
                         fontsize=7, color="white" if norm[r, c] > thresh else "black")
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(title or "EXQUISITE — confusion matrix (winning config)")
    plt.tight_layout()
    _save(os.path.join(out_dir, "figures", "confusion_matrix"), formats, dpi)


def overlap_plot(alignment: dict, out_dir, cfg):
    """Bar of top-SHAP features; green = also QUBO-selected, grey = not."""
    formats, dpi = cfg["plots"]["formats"], cfg["plots"]["dpi"]
    full_imp = alignment.get("full_importance", {})
    top = alignment.get("top_shap_features", [])
    selected = set(alignment.get("selected_in_top_k", [])) | \
        set(alignment.get("selected_not_in_top_k", []))
    if not top:
        return
    vals = [full_imp.get(f, 0.0) for f in top]
    colors = ["#2A9D54" if f in selected else "#9AA0A6" for f in top]
    plt.figure(figsize=(8, max(4, len(top) * 0.4)))
    plt.barh(top[::-1], vals[::-1], color=colors[::-1])
    plt.xlabel("SHAP importance (full-feature model)")
    plt.title(f"EXQUISITE — selected vs. top-SHAP "
              f"(overlap@{alignment.get('top_k')}={alignment.get('overlap_at_k', 0):.2f})")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#2A9D54"),
               plt.Rectangle((0, 0), 1, 1, color="#9AA0A6")]
    plt.legend(handles, ["selected", "not selected"], fontsize=8)
    plt.tight_layout()
    _save(os.path.join(out_dir, "figures", "selected_vs_shap"), formats, dpi)
