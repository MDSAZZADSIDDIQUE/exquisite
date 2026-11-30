"""Pre-registered analysis for experiments/closed_loop.py.

H1  lq40 vs qubo (EXQUISITE): paired over all (seed, k) cells, Wilcoxon.
S1  per k: lq40 vs best classical (by mean, chosen among model_topk, mi_topk
    run here and rfe/ga/pso from the 10-seed Kaggle matrix), Holm over 7 k.
S2  cliff count: cells where F1 < per-cell best classical - 0.02.
S3  ablation lq40_rand vs lq40 (does the physics prior matter?).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = "results/closed_loop/report"
KAGGLE = "results/kaggle_10seed/main/results/20261129_160515_iccit_main/metrics.csv"


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired(a, b):
    d = a - b
    p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    return dict(mean_diff=d.mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                p=p)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat(pd.read_csv(f) for f in glob.glob("results/closed_loop/*/metrics.csv"))
    kg = pd.read_csv(KAGGLE)
    kg = kg[kg.selector.isin(["rfe", "ga", "pso"])][["seed", "selector", "k", "macro_f1"]]
    allm = pd.concat([df[["seed", "selector", "k", "macro_f1"]], kg])
    P = allm.pivot_table(index=["k", "seed"], columns="selector", values="macro_f1")
    classical = ["model_topk", "mi_topk", "rfe", "ga", "pso"]

    means = P.groupby(level="k").mean()
    means.round(4).to_csv(f"{OUT}/mean_f1.csv")

    res = {"n_cells": int(len(P))}
    for m in ["lq40", "lq40_rand"]:
        res[f"{m}_vs_qubo_all"] = paired(P[m].values, P["qubo"].values)
    res["lq40_vs_lq40_rand_all"] = paired(P["lq40"].values, P["lq40_rand"].values)

    rows = []
    for k, g in P.groupby(level="k"):
        bc = g[classical].mean().idxmax()
        for m in ["lq40", "qubo"]:
            r = paired(g[m].values, g[bc].values)
            rows.append(dict(k=k, method=m, best_classical=bc, **r))
    t = pd.DataFrame(rows)
    for m in ["lq40", "qubo"]:
        s = t.method == m
        t.loc[s, "p_holm"] = holm(t.loc[s, "p"].values)
    t.round(4).to_csv(f"{OUT}/vs_best_classical.csv", index=False)

    best_cell = P[classical].max(axis=1)
    res["cliffs"] = {m: int((P[m] < best_cell - 0.02).sum())
                     for m in ["qubo", "lq40", "lq40_rand"] + classical}
    res["gate_win_rate"] = {m: float((t[t.method == m].mean_diff > 0).mean())
                            for m in ["lq40", "qubo"]}
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(means.round(4)[["qubo", "lq40", "lq40_rand", "model_topk", "mi_topk", "rfe", "ga"]])
    print(t.round(4).to_string(index=False))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
