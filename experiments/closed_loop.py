"""Closed-loop learned-Hamiltonian feature selection (EXQUISITE-CL).

Motivation (from experiments/novelty_controls.py): the hand-crafted mRMR QUBO is
a good *proposal distribution* but a poor *objective* -- within the annealer's
top-40 pool, energy is ~uncorrelated with validation accuracy. So instead of
trusting the hand-crafted energy, we LEARN the Hamiltonian from validation
feedback and anneal the learned one:

  round 0   n0 candidates from the physics prior (mRMR-QUBO annealer, as EXQUISITE)
  round r   fit a Bayesian pairwise (Ising/QUBO) surrogate  F1(x) ~ h.x + x^T W x
            to all scored subsets; draw q Thompson samples (h, W) from the
            posterior; solve each sampled QUBO EXACTLY at cardinality k with a
            swap-move simulated annealer; score the new subsets on validation.
  final     the best validation-scored subset (same rule as EXQUISITE).

The Bayesian surrogate is a GP over k-subsets whose kernel
    K(x, x') = a*s + b*s(s-1)/2,   s = |x AND x'|
is exactly Bayesian linear regression on QUBO features (x_i, x_i x_j) with
prior variances a (linear) and b (pairwise), so every posterior sample IS a
QUBO. Hyper-parameters (a, b, noise) are set by type-II maximum likelihood on
the standardised validation scores. Samples use Matheron's rule.

PRE-REGISTRATION (fixed before any run of this file; not tuned on test):
  budget 40 proxy evaluations (= EXQUISITE), n0 = 16, 3 rounds x q = 8
  proxy, proxy rows, validation split: identical to EXQUISITE's
  annealer: 32 restarts x 3000 swap moves + greedy swap polish
  seeds: the 10 paper seeds; k in {5, 8, 10, 15, 20, 25, 30}
  primary H1: lq40 >= qubo (EXQUISITE) in macro-F1, paired over 70 (seed, k)
  secondary : lq40 vs best classical per k (Holm); cliff count (F1 below the
              per-cell best classical by > 0.02); ablation lq40_rand (random
              round-0 pool instead of the physics prior).

Methods:  qubo (EXQUISITE as published), lq40, lq40_rand, model_topk, mi_topk
Usage:    python -m experiments.closed_loop --out results/closed_loop
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from experiments.novelty_controls import QUBO_ID, SEEDS, KS, qubo_pool
from experiments.run_full_matrix import _rng_for, prepare_seed
from src.config import load_config
from src.data_loader import load_dataset
from src.evaluate import evaluate_model
from src.selection import baselines
from src.selection.common import proxy_cap, proxy_fitness, shared_stats, subsample_for_proxy
from src.train import train_classifier
from src.utils import log

METHODS = ["qubo", "lq40", "lq40_rand", "model_topk", "mi_topk"]
BUDGET, N0, Q = 40, 16, 8
CL_ID = 300  # RNG stream offset for the closed-loop methods


# ---------------------------------------------------------------- surrogate
def _pair_index(d):
    iu, ju = np.triu_indices(d, 1)
    return iu, ju


def _phi(Xs, iu, ju):
    Xs = Xs.astype(float)
    return np.hstack([Xs, Xs[:, iu] * Xs[:, ju]])


def _fit_hyper(Xs, y, k):
    """Type-II ML over a small grid for (signal var, pairwise share, noise)."""
    S = Xs.astype(float) @ Xs.astype(float).T
    best = None
    npair = max(1.0, k * (k - 1) / 2)
    for v in (0.25, 0.5, 1.0, 2.0, 4.0):
        for rho in (0.0, 0.25, 0.5, 0.75):
            a, b = v * (1 - rho) / k, v * rho / npair
            Kf = a * S + b * S * (S - 1) / 2
            for s2 in (0.01, 0.05, 0.2, 0.5):
                K = Kf + s2 * np.eye(len(y))
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    continue
                al = np.linalg.solve(L.T, np.linalg.solve(L, y))
                ll = -0.5 * y @ al - np.log(np.diag(L)).sum()
                if best is None or ll > best[0]:
                    best = (ll, a, b, s2)
    return best[1:]


def thompson_qubo(Xs, yraw, k, rng):
    """One posterior sample (h, W) of the pairwise surrogate (Matheron's rule)."""
    d = Xs.shape[1]
    iu, ju = _pair_index(d)
    y = (yraw - yraw.mean()) / (yraw.std() + 1e-12)
    a, b, s2 = _fit_hyper(Xs, y, k)
    lam = np.concatenate([np.full(d, a), np.full(iu.size, b)])
    P = _phi(Xs, iu, ju)
    K = (P * lam) @ P.T + s2 * np.eye(len(y))
    th0 = rng.standard_normal(lam.size) * np.sqrt(lam)
    eps = rng.standard_normal(len(y)) * np.sqrt(s2)
    th = th0 + lam * (P.T @ np.linalg.solve(K, y - P @ th0 - eps))
    h = th[:d]
    W = np.zeros((d, d))
    W[iu, ju] = th[d:]
    W = W + W.T
    return h, W


# ------------------------------------------------- exact-k swap annealer
def anneal_k(h, W, k, rng, restarts=32, steps=3000):
    """Maximise S(x) = h.x + 1/2 x^T W x subject to |x| = k (swap moves)."""
    d = h.size
    R = restarts
    X = np.zeros((R, d), bool)
    for r in range(R):
        X[r, rng.choice(d, k, replace=False)] = True
    F = h + X.astype(float) @ W  # local fields
    rows = np.arange(R)

    def pick(mask):
        return np.argmax(rng.random(mask.shape) * mask, axis=1)

    i0, j0 = pick(X), pick(~X)
    T0 = np.std(F[rows, j0] - F[rows, i0] - W[i0, j0]) + 1e-9
    for T in np.geomspace(T0, T0 * 1e-3, steps):
        i, j = pick(X), pick(~X)
        delta = F[rows, j] - F[rows, i] - W[i, j]
        acc = (delta > 0) | (rng.random(R) < np.exp(np.minimum(delta, 0) / T))
        r = rows[acc]
        X[r, i[acc]] = False
        X[r, j[acc]] = True
        F[r] += W[j[acc]] - W[i[acc]]
    # greedy best-swap polish to a 1-swap local optimum
    for r in range(R):
        while True:
            sel, uns = np.where(X[r])[0], np.where(~X[r])[0]
            D = F[r, uns][None, :] - F[r, sel][:, None] - W[np.ix_(sel, uns)]
            a, b = np.unravel_index(np.argmax(D), D.shape)
            if D[a, b] <= 1e-12:
                break
            X[r, sel[a]], X[r, uns[b]] = False, True
            F[r] += W[uns[b]] - W[sel[a]]
    Xf = X.astype(float)
    score = Xf @ h + 0.5 * np.einsum("ri,ij,rj->r", Xf, W, Xf)
    order = np.argsort(-score)
    return X[order]


# ------------------------------------------------------------ the loop
def closed_loop(init_masks, k, score_fn, rng, budget=BUDGET, q=Q):
    seen, Xs, ys, trace = set(), [], [], []

    def add(m):
        key = tuple(np.where(m)[0])
        if key in seen:
            return False
        seen.add(key)
        Xs.append(m.copy())
        ys.append(score_fn(m))
        return True

    for m in init_masks:
        if len(Xs) >= N0:
            break
        add(m)
    trace.append(max(ys))
    while len(Xs) < budget:
        Xa, ya = np.array(Xs), np.array(ys)
        for _ in range(min(q, budget - len(Xs))):
            h, W = thompson_qubo(Xa, ya, k, rng)
            placed = False
            for cand in anneal_k(h, W, k, rng):
                if add(cand):
                    placed = True
                    break
            if not placed:  # all optima already scored: best unseen 1-swap
                base = np.array(Xs)[int(np.argmax(ys))]
                for _t in range(200):
                    m = base.copy()
                    m[rng.choice(np.where(m)[0])] = False
                    m[rng.choice(np.where(~m)[0])] = True
                    if add(m):
                        break
        trace.append(max(ys))
    best = int(np.argmax(ys))
    return Xs[best], len(Xs), trace


def distinct_random(d, k, n, rng):
    seen, out = set(), []
    while len(out) < n:
        m = np.zeros(d, bool)
        m[rng.choice(d, k, replace=False)] = True
        key = tuple(np.where(m)[0])
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def run_cell(method, seed, k, cfg, pre, arrays, shared, pool_cache):
    X_tr, y_tr, X_val, y_val, X_te, y_te = arrays
    d = X_tr.shape[1]
    trace, n_eval = None, np.nan
    t0 = time.perf_counter()
    if method in ("model_topk", "mi_topk"):
        fn = getattr(baselines, method)
        mid = {"mi_topk": 1, "model_topk": 2}[method]
        mask, _ = fn(X_tr, y_tr, X_val, y_val, k, cfg, _rng_for(seed, mid, k),
                     discrete_mask=pre.discrete_mask_, shared=shared)
    else:
        key = (seed, k)
        if key not in pool_cache:
            pool_cache.clear()
            pool_cache[key] = qubo_pool(X_tr, y_tr, k, cfg, shared,
                                        _rng_for(seed, QUBO_ID, k))
        qseed, qmasks, _, _ = pool_cache[key]
        t0 = time.perf_counter()
        Xp, yp = subsample_for_proxy(X_tr, y_tr, proxy_cap(cfg), qseed)

        def score(m):
            return proxy_fitness(Xp, yp, X_val, y_val, m, cfg, qseed)

        if method == "qubo":
            vals = [score(m) for m in qmasks]
            mask, n_eval = qmasks[int(np.argmax(vals))], len(qmasks)
        else:
            r = _rng_for(seed, CL_ID + METHODS.index(method), k)
            init = qmasks if method == "lq40" else distinct_random(d, k, N0, r)
            mask, n_eval, trace = closed_loop(init, k, score, r)
    sel_time = time.perf_counter() - t0
    model, _ = train_classifier(cfg, len(pre.classes_), seed, X_tr, y_tr,
                                X_val, y_val, mask)
    ev = evaluate_model(model, X_te[:, mask], y_te, len(pre.classes_), pre.classes_)
    return {"seed": seed, "selector": method, "k": k,
            "n_features": int(mask.sum()), "n_evals": n_eval,
            "selection_time_s": sel_time,
            "macro_f1": ev["metrics"]["macro_f1"],
            "accuracy": ev["metrics"]["accuracy"],
            "val_trace": "" if trace is None else "|".join(f"{t:.4f}" for t in trace),
            "features": "|".join(map(str, np.where(mask)[0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/edge_iiot.yaml")
    ap.add_argument("--preloaded", default="results/iccit_backup/edge_c_loaded.pkl")
    ap.add_argument("--out", default="results/closed_loop")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--ks", type=int, nargs="+", default=KS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()

    cfg = load_config(a.config, [f"data.preloaded={a.preloaded}"])
    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, "metrics.csv")
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {(r["seed"], r["k"], r["selector"]) for r in rows}
    X, y, _ = load_dataset(cfg)
    pool_cache: dict = {}
    for seed in a.seeds:
        todo = [(k, m) for k in a.ks for m in a.methods if (seed, k, m) not in done]
        if not todo:
            continue
        log(f"=== seed {seed} ({len(todo)} cells) ===")
        pre, arrays = prepare_seed(X, y, cfg, seed)
        shared = shared_stats(arrays[0], arrays[1], pre.discrete_mask_, cfg, seed)
        for k, m in todo:
            t = time.time()
            row = run_cell(m, seed, k, cfg, pre, arrays, shared, pool_cache)
            rows.append(row)
            log(f"  seed={seed} k={k:2d} {m:10s} macro_f1={row['macro_f1']:.4f} "
                f"trace={row['val_trace']} ({time.time() - t:.0f}s)")
            pd.DataFrame(rows).to_csv(out_csv, index=False)
    log("ALL DONE")


if __name__ == "__main__":
    main()
