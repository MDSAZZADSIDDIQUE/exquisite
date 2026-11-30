"""EXQUISITE — statistics for the ICCIT 2026 revision.

Reads the per-seed metrics.csv of the main matrix and of the ablation runs and
writes:
  * main_ci.csv          mean, std and 95% t-confidence interval of macro-F1
                         for every (selector, k)
  * significance.csv     per budget k: EXQUISITE (qubo) vs the best classical
                         selector at that k -- paired mean difference over
                         seeds, 95% CI, Wilcoxon signed-rank and paired t-test
                         p-values, Holm-adjusted across k
  * ablation.csv         every ablation variant: macro-F1 mean/std per k, plus
                         a paired Wilcoxon test of each variant vs full
                         EXQUISITE (Holm-adjusted)
  * efficiency.csv       efficiency columns (latency, RAM, model size,
                         selection time, telemetry bytes) at the flagship k
  * stats_summary.json   everything above in one file

Usage:
    python -m experiments.stats_report --main results/<run>/metrics.csv \
        --ablation results/ablation_*/metrics.csv --out results/iccit_stats
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

QUANTUM = "qubo"
CLASSICAL = ["mi_topk", "model_topk", "rfe", "ga", "pso"]


def t_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return (float("nan"), float("nan"))
    half = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (float(x.mean() - half), float(x.mean() + half))


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b aligned by seed. Returns mean diff, CI, Wilcoxon and t-test p."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = t_ci(diff)
    if np.allclose(diff, 0):
        p_w = 1.0
    else:
        p_w = float(stats.wilcoxon(a, b, zero_method="wilcox",
                                   alternative="two-sided").pvalue)
    p_t = float(stats.ttest_rel(a, b).pvalue) if len(diff) > 1 else float("nan")
    return {"n_seeds": int(len(diff)), "mean_diff": float(diff.mean()),
            "diff_ci_lo": lo, "diff_ci_hi": hi,
            "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum()),
            "p_wilcoxon": p_w, "p_ttest": p_t}


def main_ci(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sel, k), g in df.groupby(["selector", "k"]):
        lo, hi = t_ci(g["macro_f1"].to_numpy())
        rows.append({"selector": sel, "k": int(k), "n_seeds": len(g),
                     "macro_f1_mean": g["macro_f1"].mean(),
                     "macro_f1_std": g["macro_f1"].std(ddof=1),
                     "ci95_lo": lo, "ci95_hi": hi})
    return pd.DataFrame(rows).sort_values(["k", "selector"])


def significance(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    q = df[df["selector"] == QUANTUM]
    for k in sorted(q["k"].unique()):
        at_k = df[(df["k"] == k) & (df["selector"].isin(CLASSICAL))]
        if at_k.empty:
            continue
        best = at_k.groupby("selector")["macro_f1"].mean().idxmax()
        a = q[q["k"] == k].set_index("seed")["macro_f1"]
        b = at_k[at_k["selector"] == best].set_index("seed")["macro_f1"]
        seeds = a.index.intersection(b.index)
        res = paired_test(a.loc[seeds].to_numpy(), b.loc[seeds].to_numpy())
        rows.append({"k": int(k), "best_classical": best,
                     "qubo_mean": float(a.loc[seeds].mean()),
                     "best_classical_mean": float(b.loc[seeds].mean()), **res})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"].tolist())
        out["p_ttest_holm"] = holm(out["p_ttest"].tolist())
    return out


def ablation(paths: list[str], full_variant: str) -> pd.DataFrame:
    frames = []
    for p in paths:
        variant = os.path.basename(os.path.dirname(p))
        # run dirs look like <timestamp>_ablation_<variant>
        variant = variant.split("ablation_", 1)[-1]
        d = pd.read_csv(p)
        d = d[d["selector"] == QUANTUM].copy()
        d["variant"] = variant
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    all_ = pd.concat(frames)
    rows = []
    full = all_[all_["variant"] == full_variant]
    for (v, k), g in all_.groupby(["variant", "k"]):
        row = {"variant": v, "k": int(k), "n_seeds": len(g),
               "macro_f1_mean": g["macro_f1"].mean(),
               "macro_f1_std": g["macro_f1"].std(ddof=1)}
        if v != full_variant and len(full):
            a = full[full["k"] == k].set_index("seed")["macro_f1"]
            b = g.set_index("seed")["macro_f1"]
            seeds = a.index.intersection(b.index)
            res = paired_test(a.loc[seeds].to_numpy(), b.loc[seeds].to_numpy())
            row.update({"full_minus_variant": res["mean_diff"],
                        "p_wilcoxon": res["p_wilcoxon"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    if "p_wilcoxon" in out:
        mask = out["p_wilcoxon"].notna()
        out.loc[mask, "p_wilcoxon_holm"] = holm(out.loc[mask, "p_wilcoxon"].tolist())
    return out.sort_values(["variant", "k"])


def efficiency(df: pd.DataFrame, k: int, telemetry: dict | None) -> pd.DataFrame:
    cols = ["latency_ms_per_flow", "single_flow_ms_mean", "peak_ram_mb_inference",
            "model_size_mb", "selection_time_s", "train_time_s"]
    sub = df[(df["k"] == k) | (df["selector"] == "all_features")]
    agg = sub.groupby(["selector", "k"])[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    if telemetry:
        agg["telemetry_bytes_per_flow"] = agg["selector"].map(
            lambda s: telemetry.get("all_features" if s == "all_features" else s))
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True, help="metrics.csv of the main matrix")
    ap.add_argument("--ablation", nargs="*", default=[],
                    help="metrics.csv files (globs ok) of the ablation runs")
    ap.add_argument("--full-variant", default="hybrid_compl_select")
    ap.add_argument("--flagship-k", type=int, default=15)
    ap.add_argument("--telemetry", help="JSON {selector: bytes_per_flow} at flagship k")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.main)
    abl_paths = sorted({p for g in args.ablation for p in glob.glob(g)})
    telemetry = json.load(open(args.telemetry)) if args.telemetry else None

    ci = main_ci(df)
    sig = significance(df)
    abl = ablation(abl_paths, args.full_variant)
    eff = efficiency(df, args.flagship_k, telemetry)

    ci.to_csv(os.path.join(args.out, "main_ci.csv"), index=False)
    sig.to_csv(os.path.join(args.out, "significance.csv"), index=False)
    abl.to_csv(os.path.join(args.out, "ablation.csv"), index=False)
    eff.to_csv(os.path.join(args.out, "efficiency.csv"), index=False)
    json.dump({"main_ci": ci.to_dict("records"),
               "significance": sig.to_dict("records"),
               "ablation": abl.to_dict("records"),
               "efficiency": eff.to_dict("records")},
              open(os.path.join(args.out, "stats_summary.json"), "w"), indent=2,
              default=float)

    pd.set_option("display.width", 200)
    print(sig.to_string(index=False))
    print(abl.to_string(index=False))


if __name__ == "__main__":
    main()
