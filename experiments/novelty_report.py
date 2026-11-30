"""Summarise experiments/novelty_controls.py output.

Usage:
    python -m experiments.novelty_report --ctrl results/novelty_controls \
        --main results/kaggle_10seed/main/results/20261129_160515_iccit_main/metrics.csv
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def paired(df, a, b, ks):
    out = []
    for k in ks:
        x = df[(df.selector == a) & (df.k == k)].set_index("seed").macro_f1
        y = df[(df.selector == b) & (df.k == k)].set_index("seed").macro_f1
        s = x.index.intersection(y.index)
        diff = (x[s] - y[s]).to_numpy()
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        out.append({"k": k, "a": a, "b": b, "n": len(s), "mean_diff": diff.mean(),
                    "wins": int((diff > 0).sum()), "p": p})
    o = pd.DataFrame(out)
    o["p_holm"] = holm(o.p.to_numpy())
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", default="results/novelty_controls")
    ap.add_argument("--main", required=True)
    a = ap.parse_args()

    ctrl = pd.read_csv(os.path.join(a.ctrl, "metrics.csv"))
    cand = pd.read_csv(os.path.join(a.ctrl, "candidates.csv"))
    pub = pd.read_csv(a.main)
    pub = pub[pub.selector.isin(["mi_topk", "model_topk", "rfe", "ga", "pso",
                                 "qubo", "all_features"])]
    pub = pub.assign(selector=pub.selector.replace({"qubo": "qubo_pub"}))
    df = pd.concat([ctrl, pub[["seed", "selector", "k", "macro_f1"]]])
    ks = sorted(ctrl.k.unique())

    # 1) mean test macro-F1 table
    tab = (df[df.k.isin(ks)].pivot_table(index="k", columns="selector",
                                         values="macro_f1", aggfunc="mean"))
    print("\n== Mean test macro-F1 (10 seeds) ==")
    print(tab.round(4).to_string())
    print("\nreproduction |qubo - qubo_pub| max per-cell:",
          (df[df.selector == "qubo"].set_index(["seed", "k"]).macro_f1
           - df[df.selector == "qubo_pub"].set_index(["seed", "k"]).macro_f1)
          .abs().max().round(5))

    # 2) paired tests: qubo vs each control
    tests = pd.concat([paired(df, "qubo", b, ks) for b in
                       ["rand40", "relw40", "ga_full", "pso_full", "ga40", "pso40",
                        "ga", "pso", "model_topk", "rfe"]
                       if b in df.selector.unique()])
    print("\n== Paired Wilcoxon, qubo minus control (Holm over k) ==")
    print(tests.round(4).to_string(index=False))

    # 3) honesty gate with fair GA/PSO (full-val) in place of published GA/PSO
    classical = ["mi_topk", "model_topk", "rfe", "ga_full", "pso_full"]
    wins = 0
    for k in ks:
        q = tab.loc[k, "qubo"]
        best = max(tab.loc[k, c] for c in classical if c in tab.columns)
        wins += int(q >= best)
    print(f"\nGate win rate vs {classical}: {wins}/{len(ks)} = {wins/len(ks):.2f}")

    # 4) candidate-pool quality (val proxy F1, same proxy rows/val split)
    qc = cand[cand.get("pool").isna()] if "pool" in cand else cand
    qc = qc.assign(pool="qubo")
    oc = cand[cand["pool"].notna()] if "pool" in cand else cand.iloc[:0]
    allc = pd.concat([qc, oc])
    pool = (allc.groupby(["pool", "seed", "k"]).val_proxy_f1
            .agg(["mean", "max", lambda s: s.quantile(0.9)]).reset_index())
    pool.columns = ["pool", "seed", "k", "mean", "max", "p90"]
    print("\n== Candidate-pool quality: val proxy macro-F1 (mean over seeds) ==")
    print(pool.groupby(["k", "pool"])[["mean", "p90", "max"]].mean()
          .unstack("pool").round(4).to_string())

    # 5) energy vs accuracy inside the QUBO pool
    rows = []
    for (s, k), g in qc.groupby(["seed", "k"]):
        rho = spearmanr(g.energy, g.val_proxy_f1).correlation
        rho_t = spearmanr(g.energy, g.test_proxy_f1).correlation
        e0 = g[g.energy_rank == 0].iloc[0]
        ch = g[g.chosen].iloc[0]
        rows.append({"seed": s, "k": k, "rho_energy_val": rho,
                     "rho_energy_test": rho_t,
                     "chosen_energy_rank": int(ch.energy_rank),
                     "lowest_energy_test_proxy": e0.test_proxy_f1,
                     "chosen_test_proxy": ch.test_proxy_f1,
                     "best_in_pool_test_proxy": g.test_proxy_f1.max()})
    en = pd.DataFrame(rows)
    print("\n== Energy vs accuracy inside the 40 QUBO candidates ==")
    print(en.groupby("k").agg(
        rho_val=("rho_energy_val", "mean"), rho_test=("rho_energy_test", "mean"),
        chosen_rank_median=("chosen_energy_rank", "median"),
        lowestE_test=("lowest_energy_test_proxy", "mean"),
        chosen_test=("chosen_test_proxy", "mean"),
        oracle_test=("best_in_pool_test_proxy", "mean")).round(4).to_string())

    # 6) evaluations and time
    print("\n== Evaluations / selection time ==")
    print(ctrl.groupby("selector")[["n_evals", "selection_time_s"]].mean()
          .round(2).to_string())

    out = os.path.join(a.ctrl, "report")
    os.makedirs(out, exist_ok=True)
    tab.to_csv(os.path.join(out, "mean_f1.csv"))
    tests.to_csv(os.path.join(out, "paired_tests.csv"), index=False)
    pool.to_csv(os.path.join(out, "pool_quality.csv"), index=False)
    en.to_csv(os.path.join(out, "energy_vs_accuracy.csv"), index=False)
    json.dump({"gate_win_rate_fair": wins / len(ks)},
              open(os.path.join(out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
