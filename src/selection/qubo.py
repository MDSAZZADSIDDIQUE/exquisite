"""Quantum-inspired feature selection: mRMR-as-QUBO, solved by simulated annealing.

We minimise, over binary x_i in {0,1} (1 = feature selected):

    H(x) = - alpha * sum_i R_i x_i
           + beta  * sum_{i<j} Q_ij x_i x_j
           + gamma * (sum_i x_i - k)^2

with R_i = MI(feature_i, label) (relevance) and Q_ij = |corr(i, j)| (redundancy),
both from the TRAIN split. Using x_i^2 = x_i, the standard QUBO terms are:

    diagonal (linear) for i : -alpha*R_i + gamma*(1 - 2k)
    off-diagonal for (i<j)  :  beta*Q_ij + 2*gamma
    (the constant gamma*k^2 is dropped; it does not affect the argmin)

Solver: dwave-samplers' SimulatedAnnealingSampler when available; otherwise a
built-in pure-NumPy simulated annealer so the method has no hard external dep.
"""
from __future__ import annotations

import numpy as np

from .common import (enforce_cardinality, normalize_01, proxy_cap,
                     proxy_fitness, resolve_relevance, shared_stats,
                     subsample_for_proxy)


def build_qubo(R: np.ndarray, Q: np.ndarray, k: int, alpha: float, beta: float,
               gamma: float, normalize: bool = True) -> dict:
    """Return the QUBO as a dict {(i,i): linear, (i,j): quadratic} (i<j).

    Relevance contributes ~k linear terms while redundancy contributes ~k^2/2
    pairwise terms, so raw beta would swamp relevance as k grows. We divide the
    redundancy coefficient by (k-1) so both totals scale as O(k), keeping the
    mRMR trade-off balanced across the whole feature-budget grid.
    """
    R = normalize_01(R) if normalize else np.asarray(R, dtype=float)
    Q = (Q / Q.max() if (normalize and Q.max() > 0) else np.asarray(Q, dtype=float))
    d = R.size
    beta_eff = beta / max(1, k - 1)

    qubo: dict[tuple[int, int], float] = {}
    lin = -alpha * R + gamma * (1.0 - 2.0 * k)
    for i in range(d):
        qubo[(i, i)] = float(lin[i])
    quad = beta_eff * Q + 2.0 * gamma
    for i in range(d):
        for j in range(i + 1, d):
            qubo[(i, j)] = float(quad[i, j])
    return qubo


def _qubo_to_dense(qubo: dict, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Split a QUBO dict into a linear vector and a symmetric coupling matrix."""
    lin = np.zeros(d)
    C = np.zeros((d, d))
    for (i, j), v in qubo.items():
        if i == j:
            lin[i] = v
        else:
            C[i, j] = v
            C[j, i] = v
    return lin, C


def _energy(x: np.ndarray, lin: np.ndarray, C: np.ndarray) -> float:
    return float(lin @ x + 0.5 * x @ C @ x)


def _numpy_anneal(qubo: dict, d: int, num_reads: int, num_sweeps: int,
                  seed: int, top: int) -> list[tuple[np.ndarray, float]]:
    """Pure-NumPy simulated annealing fallback; returns top low-energy candidates."""
    rng = np.random.default_rng(seed)
    lin, C = _qubo_to_dense(qubo, d)
    temps = np.geomspace(max(1e-3, np.abs(lin).mean() + 1.0), 1e-3, num_sweeps)

    found: dict[tuple, float] = {}
    for _ in range(num_reads):
        x = rng.integers(0, 2, size=d).astype(float)
        e = _energy(x, lin, C)
        for T in temps:
            for i in rng.permutation(d):
                delta = (1 - 2 * x[i]) * (lin[i] + C[i] @ x)
                if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-9)):
                    x[i] = 1 - x[i]
                    e += delta
        found[tuple(x.astype(int))] = e
    ordered = sorted(found.items(), key=lambda kv: kv[1])[:max(1, top)]
    return [(np.array(s, dtype=bool), float(e)) for s, e in ordered]


def _solve(qubo: dict, d: int, num_reads: int, num_sweeps: int, seed: int,
           top: int) -> tuple[list[tuple[np.ndarray, float]], str]:
    """Solve the QUBO; return up to `top` distinct lowest-energy candidate samples.

    Prefers dwave-samplers, then neal, then the NumPy fallback.
    """
    def _from_sampleset(res):
        cands, seen = [], set()
        for datum in res.data(["sample", "energy"], sorted_by="energy"):
            key = tuple(int(datum.sample[i]) for i in range(d))
            if key in seen:
                continue
            seen.add(key)
            cands.append((np.array(key, dtype=bool), float(datum.energy)))
            if len(cands) >= max(1, top):
                break
        return cands

    try:
        from dwave.samplers import SimulatedAnnealingSampler
        res = SimulatedAnnealingSampler().sample_qubo(
            qubo, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
        return _from_sampleset(res), "dwave-samplers"
    except Exception:
        pass
    try:
        import neal
        res = neal.SimulatedAnnealingSampler().sample_qubo(
            qubo, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
        return _from_sampleset(res), "neal"
    except Exception:
        pass
    return _numpy_anneal(qubo, d, num_reads, num_sweeps, seed, top), "numpy-sa"


def select(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None,
           shared=None) -> tuple[np.ndarray, dict]:
    """QUBO/SA feature selector. Returns (boolean mask, info).

    When ``candidate_select`` is on, the annealer's top low-energy subsets are
    re-ranked by validation macro-F1 of a fast proxy (energy is only a proxy for
    downstream accuracy). This is the same val-based selection GA/PSO/RFE use, so
    it stays a fair, leakage-safe comparison while reducing SA run-to-run variance.
    """
    seed = int(rng.integers(0, 2**31 - 1))
    qcfg = cfg["selection"]["qubo"]
    if shared is None:
        shared = shared_stats(X_tr, y_tr, discrete_mask, cfg, seed)
    src = qcfg.get("relevance_source", "mi")
    R = resolve_relevance(shared, src)
    Q = shared["redundancy"]
    d = R.size
    enforce = cfg["selection"].get("enforce_k", True)
    rank_score = normalize_01(R)

    qubo = build_qubo(R, Q, k, qcfg["alpha"], qcfg["beta"], qcfg["gamma"],
                      normalize=qcfg.get("normalize", True))
    use_val = bool(qcfg.get("candidate_select", False))
    top = int(qcfg.get("top_candidates", 20)) if use_val else 1
    candidates, solver = _solve(qubo, d, int(qcfg["num_reads"]),
                                int(qcfg["num_sweeps"]), seed, top)

    def _shape(raw):
        return enforce_cardinality(raw, k, rank_score) if enforce else raw

    raw_count = int(candidates[0][0].sum())
    if use_val and len(candidates) > 1:
        # Train the proxy on a subsample (speed) but RANK on the FULL val set:
        # ranking on a small val subsample overfits its noise and picks
        # test-suboptimal subsets (notably at larger k).
        cap = proxy_cap(cfg)
        Xp, yp = subsample_for_proxy(X_tr, y_tr, cap, seed)
        scored = [(proxy_fitness(Xp, yp, X_val, y_val, _shape(raw), cfg, seed), raw, e)
                  for raw, e in candidates]
        fit, raw, energy = max(scored, key=lambda t: t[0])
        mask, n_eval = _shape(raw), len(candidates)
    else:
        raw, energy = candidates[0]
        mask, fit, n_eval = _shape(raw), None, 1

    info = {
        "method": "qubo", "solver": solver, "energy": energy,
        "relevance_source": src, "candidate_select": use_val,
        "n_candidates": n_eval, "val_fitness": fit, "k_requested": int(k),
        "n_selected_raw": raw_count, "n_selected": int(mask.sum()),
    }
    return mask, info
