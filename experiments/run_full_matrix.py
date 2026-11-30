"""EXQUISITE — full experiment matrix.

Runs {selectors} x {k grid} x {seeds} on one dataset, producing a tidy metrics
table plus the paper figures and an explicit honesty-gate verdict on whether the
quantum-inspired selector actually wins on the accuracy-vs-#features frontier.

Usage:
    python -m experiments.run_full_matrix --config configs/edge_iiot.yaml
    python -m experiments.run_full_matrix --config configs/smoke.yaml
    python -m experiments.run_full_matrix --config configs/default.yaml \
        --set selection.methods=[qubo,mi_topk,all_features]
"""
from __future__ import annotations

import argparse
import os
import traceback

import numpy as np
import pandas as pd

from src import plots
from src.benchmark import benchmark_model
from src.config import load_config, save_config, set_seeds
from src.data_loader import load_dataset
from src.evaluate import evaluate_model
from src.preprocessing import Preprocessor, make_splits, resample_train
from src.selection.common import shared_stats
from src.selection.registry import K_INVARIANT, get_selector
from src.train import train_classifier
from src.utils import (log, make_run_dir, print_banner, save_json)


# --------------------------------------------------------------------------- #
# Per-seed data preparation (leakage-safe).
# --------------------------------------------------------------------------- #
def prepare_seed(X, y, cfg, seed):
    set_seeds(seed)
    splits = make_splits(X, y, cfg, seed)
    pre = Preprocessor(scaler=cfg["preprocess"]["scaler"]).fit(
        splits["X_train"], splits["y_train"])

    X_tr = pre.transform(splits["X_train"])
    y_tr = pre.transform_labels(splits["y_train"])
    X_val = pre.transform(splits["X_val"])
    y_val = pre.transform_labels(splits["y_val"])
    X_te = pre.transform(splits["X_test"])
    y_te = pre.transform_labels(splits["y_test"])

    X_tr, y_tr = resample_train(X_tr, y_tr, cfg, seed)
    return pre, (X_tr, y_tr, X_val, y_val, X_te, y_te)


def _rng_for(seed, method_id, k):
    return np.random.default_rng([int(seed), int(method_id), int(k)])


def run_one_cell(method, method_id, k, cfg, pre, data, seed):
    """Select -> train -> evaluate -> benchmark for a single matrix cell."""
    import time

    X_tr, y_tr, X_val, y_val, X_te, y_te, shared = data
    n_classes = len(pre.classes_)
    selector = get_selector(method)
    rng = _rng_for(seed, method_id, k)

    t0 = time.perf_counter()
    mask, info = selector(X_tr, y_tr, X_val, y_val, k, cfg, rng,
                          discrete_mask=pre.discrete_mask_, shared=shared)
    sel_time = time.perf_counter() - t0

    model, train_time = train_classifier(
        cfg, n_classes, seed, X_tr, y_tr, X_val, y_val, mask)
    ev = evaluate_model(model, X_te[:, mask], y_te, n_classes, pre.classes_)
    bench = benchmark_model(model, X_te[:, mask], cfg)

    selected_names = [pre.feature_names_[i] for i in np.where(mask)[0]]
    row = {
        "seed": seed, "selector": method, "k": int(k),
        "n_features": int(mask.sum()),
        "selection_time_s": float(sel_time),
        "train_time_s": float(train_time),
        "solver": info.get("solver", ""),
        "qubo_energy": info.get("energy", np.nan),
    }
    row.update({kk: vv for kk, vv in ev["metrics"].items() if kk != "per_class_f1"})
    row.update(bench)
    return row, selected_names, ev


# --------------------------------------------------------------------------- #
# Winner selection + honesty gate.
# --------------------------------------------------------------------------- #
def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    return df.groupby(["selector", "k"], as_index=False)[num].mean()


def pareto_mask(agg: pd.DataFrame) -> np.ndarray:
    """Boolean mask of non-dominated points (min features, max F1).

    A point is dominated if another has features <= and macro-F1 >=, strictly
    better in at least one. This correctly handles ties at equal feature counts
    (only the best-F1 point at a given budget can be on the frontier).
    """
    pts = agg[["n_features", "macro_f1"]].to_numpy()
    n = len(pts)
    on = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (pts[j, 0] <= pts[i, 0] and pts[j, 1] >= pts[i, 1]
                    and (pts[j, 0] < pts[i, 0] or pts[j, 1] > pts[i, 1])):
                on[i] = False
                break
    return on


def honesty_gate(agg: pd.DataFrame, quantum="qubo") -> dict:
    """Is the quantum-inspired selector actually on/above the classical frontier?"""
    agg = agg.copy()
    agg["on_frontier"] = pareto_mask(agg)
    q = agg[agg["selector"] == quantum]
    quantum_on_frontier = bool(q["on_frontier"].any()) if len(q) else False

    # Budget-matched comparison vs the best non-quantum selector at each k.
    wins, total = 0, 0
    classical = agg[agg["selector"] != quantum]
    for k in sorted(q["k"].unique()):
        qf = q[q["k"] == k]["macro_f1"].max()
        cf = classical[classical["k"] == k]["macro_f1"]
        if len(cf):
            total += 1
            wins += int(qf >= cf.max())
    win_rate = wins / total if total else 0.0

    passed = quantum_on_frontier and win_rate >= 0.5
    return {
        "quantum_selector": quantum,
        "quantum_on_frontier": quantum_on_frontier,
        "budget_matched_win_rate": float(win_rate),
        "passed": bool(passed),
        "verdict": (
            f"PASSED — '{quantum}' is on the accuracy-vs-#features Pareto frontier "
            f"and wins {win_rate:.0%} of budget-matched comparisons."
            if passed else
            f"NOT PASSED — '{quantum}' does not dominate the frontier "
            f"(win rate {win_rate:.0%}). Report the winning method straight; "
            f"do not claim quantum superiority."
        ),
    }


def choose_winner(agg: pd.DataFrame, gate: dict, ref_f1: float, cfg: dict) -> dict:
    """Winner = smallest feature subset within tolerance of the all-features F1.

    Excludes all_features (that is the reference, not a selection result). If the
    honesty gate passed, the pool is restricted to the quantum selector; otherwise
    it is the best sparse selector we found (reported straight, no quantum claim).
    """
    tol = float(cfg["selection"].get("winner_tolerance_pct", 2.0)) / 100.0
    sparse = agg[agg["selector"] != "all_features"]
    if gate.get("passed"):
        pool = sparse[sparse["selector"] == gate["quantum_selector"]]
    else:
        pool = sparse
    if pool.empty:
        pool = agg  # degenerate: only all_features present

    target = ref_f1 * (1.0 - tol) if ref_f1 == ref_f1 else -np.inf
    qualifying = pool[pool["macro_f1"] >= target]
    if not qualifying.empty:  # smallest subset that still matches the reference
        best = qualifying.sort_values(["n_features", "macro_f1"],
                                      ascending=[True, False]).iloc[0]
        matched = True
    else:                     # nothing matched -> best sparse F1 we achieved
        best = pool.sort_values(["macro_f1", "n_features"],
                                ascending=[False, True]).iloc[0]
        matched = False
    return {"selector": str(best["selector"]), "k": int(best["k"]),
            "macro_f1": float(best["macro_f1"]),
            "n_features": float(best["n_features"]),
            "within_tolerance": bool(matched)}


# --------------------------------------------------------------------------- #
# Explainability + figures for the winning configuration.
# --------------------------------------------------------------------------- #
def explain_and_plot_winner(cfg, run_dir, X, y, winner, df):
    base_seed = cfg["run"]["seed"]
    pre, (X_tr, y_tr, X_val, y_val, X_te, y_te) = prepare_seed(X, y, cfg, base_seed)
    n_classes = len(pre.classes_)
    shared = shared_stats(X_tr, y_tr, pre.discrete_mask_, cfg, base_seed)

    method, k = winner["selector"], winner["k"]
    rng = _rng_for(base_seed, 999, k)
    mask, _ = get_selector(method)(X_tr, y_tr, X_val, y_val, k, cfg, rng,
                                   discrete_mask=pre.discrete_mask_, shared=shared)
    model, _ = train_classifier(cfg, n_classes, base_seed, X_tr, y_tr,
                                X_val, y_val, mask)
    ev = evaluate_model(model, X_te[:, mask], y_te, n_classes, pre.classes_)

    plots.confusion_matrix_plot(ev["confusion_matrix"], pre.classes_, run_dir, cfg,
                                title=f"EXQUISITE — confusion matrix "
                                      f"({method}, k={k})")
    selected_names = [pre.feature_names_[i] for i in np.where(mask)[0]]
    save_json({"winner": winner, "selected_features": selected_names},
              os.path.join(run_dir, "selected_features.json"))

    alignment = None
    if cfg["explain"]["enabled"]:
        try:
            from src import explain
            full_mask = np.ones(X_tr.shape[1], dtype=bool)
            full_model, _ = train_classifier(cfg, n_classes, base_seed, X_tr, y_tr,
                                             X_val, y_val, full_mask)
            n = min(int(cfg["explain"]["max_samples"]), X_te.shape[0])
            rs = np.random.default_rng(base_seed).choice(X_te.shape[0], n, replace=False)
            out = explain.explain_run(
                run_dir, cfg, model, X_te[rs][:, mask], selected_names,
                list(pre.classes_), full_model, X_te[rs], pre.feature_names_)
            alignment = out["alignment"]
            plots.overlap_plot(alignment, run_dir, cfg)
            log(f"SHAP alignment: overlap@{alignment['top_k']}="
                f"{alignment['overlap_at_k']:.2f}, jaccard={alignment['jaccard']:.2f}")
        except Exception as exc:
            log(f"Explainability step skipped ({type(exc).__name__}: {exc}). "
                f"Core results are unaffected.")
            traceback.print_exc()

    # Frontier figures (use the whole matrix).
    plots.pareto_frontier(df, run_dir, cfg)
    plots.f1_vs_latency(df, run_dir, cfg)
    return alignment


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="EXQUISITE full experiment matrix")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="Override config, e.g. --set selection.target_k_grid=[5,10]")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print_banner("Full experiment matrix")

    methods = list(cfg["selection"]["methods"])
    if cfg["selection"].get("qiea", {}).get("enabled") and "qiea" not in methods:
        methods.append("qiea")
    # Fixed per-selector ids so a selector's RNG stream does not depend on which
    # other selectors are in the run (an ablation running only `qubo` must draw
    # the same annealer seeds as the full matrix). The order matches the
    # edge_iiot.yaml method list used for the published results.
    canonical = ["all_features", "mi_topk", "model_topk", "rfe", "ga", "pso",
                 "qubo", "qiea"]
    method_id = {m: (canonical.index(m) if m in canonical else 100 + i)
                 for i, m in enumerate(methods)}
    k_grid = list(cfg["selection"]["target_k_grid"])
    seeds = list(cfg["run"]["seeds"])

    run_dir = make_run_dir(cfg["run"]["out_dir"], cfg["run"]["name"])
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    log(f"Run dir: {run_dir}")
    log(f"Selectors={methods} | k_grid={k_grid} | seeds={seeds}")

    X, y, meta = load_dataset(cfg)
    save_json(meta, os.path.join(run_dir, "dataset_meta.json"))
    d = X.shape[1]

    rows, selected_log = [], {}
    for seed in seeds:
        log(f"=== seed {seed} ===")
        pre, arrays = prepare_seed(X, y, cfg, seed)
        X_tr, y_tr, X_val, y_val, X_te, y_te = arrays
        shared = shared_stats(X_tr, y_tr, pre.discrete_mask_, cfg, seed)
        data = (X_tr, y_tr, X_val, y_val, X_te, y_te, shared)

        for method in methods:
            ks = [d] if method in K_INVARIANT else k_grid
            for k in ks:
                tag = f"{method} k={k} seed={seed}"
                try:
                    row, names, _ = run_one_cell(method, method_id[method], k,
                                                 cfg, pre, data, seed)
                    rows.append(row)
                    selected_log[f"{seed}|{method}|{k}"] = names
                    log(f"  {tag:30s} -> macro_f1={row['macro_f1']:.4f} "
                        f"| feats={row['n_features']} "
                        f"| {row['latency_ms_per_flow']:.4f} ms/flow")
                except Exception as exc:
                    log(f"  {tag:30s} -> FAILED ({type(exc).__name__}: {exc})")
                    traceback.print_exc()

        # Persist partial results after each seed.
        pd.DataFrame(rows).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
    save_json(selected_log, os.path.join(run_dir, "selected_features_all.json"))

    agg = aggregate(df)
    agg.to_csv(os.path.join(run_dir, "metrics_aggregated.csv"), index=False)

    ref = agg[agg["selector"] == "all_features"]
    ref_f1 = float(ref["macro_f1"].iloc[0]) if len(ref) else float("nan")

    gate = honesty_gate(agg) if "qubo" in methods else {
        "passed": False, "verdict": "No quantum selector in run.", "quantum_selector": "qubo"}
    winner = choose_winner(agg, gate, ref_f1, cfg)
    log(f"Honesty gate: {gate['verdict']}")
    log(f"Winner: {winner['selector']} (k={winner['k']}) "
        f"macro_f1={winner['macro_f1']:.4f}, feats={winner['n_features']:.0f}")

    alignment = explain_and_plot_winner(cfg, run_dir, X, y, winner, df)

    # Headline vs all-features reference (ref_f1 computed above).
    gap_pct = (100.0 * (ref_f1 - winner["macro_f1"]) / ref_f1
               if ref_f1 == ref_f1 and ref_f1 > 0 else float("nan"))
    win_rows = agg[(agg["selector"] == winner["selector"]) & (agg["k"] == winner["k"])]
    latency = float(win_rows["latency_ms_per_flow"].iloc[0]) if len(win_rows) else float("nan")

    summary = {
        "run_dir": run_dir,
        "dataset": meta["target"], "n_total_features": d,
        "n_classes": meta["n_classes"], "seeds": seeds,
        "all_features_macro_f1": ref_f1,
        "winner": winner,
        "winner_latency_ms_per_flow": latency,
        "macro_f1_gap_vs_all_features_pct": gap_pct,
        "honesty_gate": gate,
        "headline": (
            f"{winner['selector']} matches all-features macro-F1 within "
            f"{gap_pct:.2f}% using {winner['n_features']:.0f}/{d} features "
            f"at {latency:.4f} ms/flow."
        ),
        "shap_alignment": alignment,
    }
    save_json(summary, os.path.join(run_dir, "summary.json"))

    print_banner("RESULTS")
    print(f"  {summary['headline']}")
    print(f"  Honesty gate: {gate['verdict']}")
    print(f"  Artifacts: {run_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
