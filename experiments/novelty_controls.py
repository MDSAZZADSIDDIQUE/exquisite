"""Control experiments for the novelty claim (ICCIT 2026 revision, R10/R9).

Question: is EXQUISITE's gain due to the QUBO producing *good candidates*, or
would any 40 candidates re-ranked on validation do as well? And is the lead
over GA/PSO an artefact of GA/PSO scoring on a 5k-row validation subsample?

For every seed x k, all candidate-based selectors share the same proxy model,
the same proxy training rows, and score on the FULL validation split:

  qubo      EXQUISITE exactly as published (same RNG stream); additionally logs
            every one of its 40 candidates (energy, val proxy F1, test proxy F1)
  rand40    40 distinct uniformly random k-subsets
  relw40    40 distinct k-subsets sampled with probability ~ hybrid relevance
            (same relevance as the QUBO, but no pairwise redundancy term)
  ga_full   GA, published settings (154 evals), scored on the full val split
  pso_full  PSO, published settings (154 evals), scored on the full val split
  ga40      GA with 8 x (1+4) = 40 evals, full val split (evaluation-matched)
  pso40     PSO with 40 evals, full val split (evaluation-matched)

The winner of each is trained with the same XGBoost and scored on test.
Test data are used only for reporting (and the per-candidate diagnostic).

Usage:
    python -m experiments.novelty_controls --out results/novelty_controls \
        [--seeds 42 1337] [--ks 5 8] [--methods qubo rand40]
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd

from experiments.run_full_matrix import _rng_for, prepare_seed
from src.config import load_config
from src.data_loader import load_dataset
from src.evaluate import evaluate_model
from src.selection import baselines
from src.selection.common import (enforce_cardinality, normalize_01, proxy_cap,
                                  proxy_fitness, resolve_relevance, shared_stats,
                                  subsample_for_proxy)
from src.selection.qubo import _solve, build_qubo
from src.train import train_classifier
from src.utils import log

SEEDS = [42, 1337, 2026, 7, 123, 314, 777, 1001, 2718, 9999]
KS = [5, 8, 10, 15, 20, 25, 30]
METHODS = ["qubo", "rand40", "relw40", "ga_full", "pso_full", "ga40", "pso40"]
_POOL: dict = {}
QUBO_ID = 6  # canonical method id of qubo in run_full_matrix (same RNG stream)


def distinct_subsets(draw, n, d, max_tries=10000):
    seen, out = set(), []
    for _ in range(max_tries):
        m = draw()
        key = tuple(np.where(m)[0])
        if key not in seen:
            seen.add(key)
            out.append(m)
        if len(out) >= n:
            break
    return out


def qubo_pool(X_tr, y_tr, k, cfg, shared, rng):
    """Replicates qubo.select's candidate generation (identical RNG use)."""
    qseed = int(rng.integers(0, 2**31 - 1))
    qcfg = cfg["selection"]["qubo"]
    R = resolve_relevance(shared, qcfg.get("relevance_source", "mi"))
    rank_score = normalize_01(R)
    qubo = build_qubo(R, shared["redundancy"], k, qcfg["alpha"], qcfg["beta"],
                      qcfg["gamma"], normalize=qcfg.get("normalize", True))
    cands, _ = _solve(qubo, R.size, int(qcfg["num_reads"]),
                      int(qcfg["num_sweeps"]), qseed, int(qcfg["top_candidates"]))
    masks = [enforce_cardinality(raw, k, rank_score) for raw, _ in cands]
    energies = [e for _, e in cands]
    return qseed, masks, energies, rank_score


def run_cell(method, seed, k, cfg, pre, arrays, shared, cand_rows):
    X_tr, y_tr, X_val, y_val, X_te, y_te = arrays
    d = X_tr.shape[1]
    t0 = time.perf_counter()
    n_eval = np.nan
    # Proxy rows: identical to EXQUISITE's (same qubo seed) for every
    # candidate-pool method, so only the candidate source differs.
    key = (seed, k)
    if key not in _POOL:
        _POOL.clear()
        _POOL[key] = qubo_pool(X_tr, y_tr, k, cfg, shared,
                               _rng_for(seed, QUBO_ID, k))
    qseed, qmasks, qenergies, rank_score = _POOL[key]
    Xp, yp = subsample_for_proxy(X_tr, y_tr, proxy_cap(cfg), qseed)

    def score_pool(masks):
        return [proxy_fitness(Xp, yp, X_val, y_val, m, cfg, qseed) for m in masks]

    if method in ("qubo", "rand40", "relw40"):
        if method == "qubo":
            masks = qmasks
            t0 = time.perf_counter()  # (pool already built; time below excludes it)
        else:
            r = _rng_for(seed, 200 + METHODS.index(method), k)
            if method == "rand40":
                def draw():
                    m = np.zeros(d, bool)
                    m[r.choice(d, k, replace=False)] = True
                    return m
            else:
                p = rank_score + 0.05
                p = p / p.sum()

                def draw():
                    m = np.zeros(d, bool)
                    m[r.choice(d, k, replace=False, p=p)] = True
                    return m
            masks = distinct_subsets(draw, len(qmasks), d)
        vals = score_pool(masks)
        best = int(np.argmax(vals))
        mask, n_eval = masks[best], len(masks)
        if method == "qubo":  # energy-vs-accuracy diagnostic for every candidate
            for i, (m, e, v) in enumerate(zip(masks, qenergies, vals)):
                tst = proxy_fitness(Xp, yp, X_te, y_te, m, cfg, qseed)
                cand_rows.append({"seed": seed, "k": k, "energy_rank": i,
                                  "energy": e, "val_proxy_f1": v,
                                  "test_proxy_f1": tst, "chosen": i == best})
        # matching pools for the controls (val proxy only) -> pool quality
        else:
            for i, v in enumerate(vals):
                cand_rows.append({"seed": seed, "k": k, "pool": method,
                                  "energy_rank": i, "val_proxy_f1": v,
                                  "chosen": i == best})
    else:
        c = copy.deepcopy(cfg)
        c["selection"]["proxy"]["full_val"] = True
        base = method.split("_")[0].rstrip("40")
        if method.endswith("40"):
            if base == "ga":
                c["selection"]["ga"].update(population=8, generations=4)
            else:
                c["selection"]["pso"].update(particles=8, iterations=4)
        mid = {"ga": 4, "pso": 5}[base]  # canonical ids -> same RNG as published
        fn = baselines.ga if base == "ga" else baselines.pso
        mask, _ = fn(X_tr, y_tr, X_val, y_val, k, c, _rng_for(seed, mid, k))
        g = c["selection"][base]
        pop = g.get("population", g.get("particles"))
        gens = g.get("generations", g.get("iterations"))
        n_eval = pop * (1 + gens)
    sel_time = time.perf_counter() - t0

    model, _ = train_classifier(cfg, len(pre.classes_), seed, X_tr, y_tr,
                                X_val, y_val, mask)
    ev = evaluate_model(model, X_te[:, mask], y_te, len(pre.classes_), pre.classes_)
    return {"seed": seed, "selector": method, "k": k,
            "n_features": int(mask.sum()), "n_evals": n_eval,
            "selection_time_s": sel_time,
            "macro_f1": ev["metrics"]["macro_f1"],
            "accuracy": ev["metrics"]["accuracy"],
            "features": "|".join(map(str, np.where(mask)[0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/edge_iiot.yaml")
    ap.add_argument("--preloaded", default="results/iccit_backup/edge_c_loaded.pkl")
    ap.add_argument("--out", default="results/novelty_controls")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--ks", type=int, nargs="+", default=KS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()

    cfg = load_config(a.config, [f"data.preloaded={a.preloaded}"])
    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, "metrics.csv")
    cand_csv = os.path.join(a.out, "candidates.csv")
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    cands = pd.read_csv(cand_csv).to_dict("records") if os.path.exists(cand_csv) else []
    done = {(r["seed"], r["k"], r["selector"]) for r in rows}

    X, y, _ = load_dataset(cfg)
    for seed in a.seeds:
        todo = [(k, m) for k in a.ks for m in a.methods if (seed, k, m) not in done]
        if not todo:
            continue
        log(f"=== seed {seed} ({len(todo)} cells) ===")
        pre, arrays = prepare_seed(X, y, cfg, seed)
        shared = shared_stats(arrays[0], arrays[1], pre.discrete_mask_, cfg, seed)
        for k, m in todo:
            t = time.time()
            row = run_cell(m, seed, k, cfg, pre, arrays, shared, cands)
            rows.append(row)
            log(f"  seed={seed} k={k:2d} {m:9s} macro_f1={row['macro_f1']:.4f} "
                f"({time.time() - t:.0f}s)")
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            pd.DataFrame(cands).to_csv(cand_csv, index=False)
    log("ALL DONE")


if __name__ == "__main__":
    main()
