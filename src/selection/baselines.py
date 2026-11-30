"""Classical baseline selectors, all fit on the TRAIN split.

Uniform interface (matches qubo.select):
    select(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None, shared=None)
        -> (boolean mask over original features, info dict)
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from .common import (compute_model_relevance, compute_relevance,
                     enforce_cardinality, normalize_01, proxy_cap, proxy_fitness,
                     shared_stats, subsample_for_proxy)


def _relevance(X_tr, y_tr, discrete_mask, cfg, seed, shared):
    if shared is not None and "relevance" in shared:
        return shared["relevance"]
    return compute_relevance(X_tr, y_tr, discrete_mask, seed)


def all_features(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None,
                 shared=None):
    d = X_tr.shape[1]
    mask = np.ones(d, dtype=bool)
    return mask, {"method": "all_features", "n_selected": int(d)}


def mi_topk(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None, shared=None):
    seed = int(rng.integers(0, 2**31 - 1))
    R = _relevance(X_tr, y_tr, discrete_mask, cfg, seed, shared)
    order = np.argsort(R)[::-1][:k]
    mask = np.zeros(R.size, dtype=bool)
    mask[order] = True
    return mask, {"method": "mi_topk", "n_selected": int(mask.sum())}


def model_topk(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None, shared=None):
    """SelectFromModel-style: top-k by model feature importance (filter wrapper)."""
    seed = int(rng.integers(0, 2**31 - 1))
    if shared is not None and "relevance_model" in shared:
        R = shared["relevance_model"]
    else:
        kind = cfg["selection"]["qubo"].get("relevance_model", "rf")
        R = compute_model_relevance(X_tr, y_tr, kind, seed)
    order = np.argsort(R)[::-1][:k]
    mask = np.zeros(R.size, dtype=bool)
    mask[order] = True
    return mask, {"method": "model_topk", "n_selected": int(mask.sum())}


def rfe(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None, shared=None):
    seed = int(rng.integers(0, 2**31 - 1))
    kind = cfg["selection"]["rfe"].get("estimator", "rf")
    step = cfg["selection"]["rfe"].get("step", 0.2)
    if kind == "logreg":
        est = LogisticRegression(max_iter=200, random_state=seed, n_jobs=1)
    else:
        est = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=-1)
    k = int(min(max(k, 1), X_tr.shape[1]))
    selector = RFE(est, n_features_to_select=k, step=step)
    selector.fit(X_tr, y_tr)
    mask = selector.support_.astype(bool)
    return mask, {"method": "rfe", "estimator": kind, "n_selected": int(mask.sum())}


def ga(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None, shared=None):
    """Fixed-cardinality genetic algorithm (wrapper, proxy-scored)."""
    seed = int(rng.integers(0, 2**31 - 1))
    gcfg = cfg["selection"]["ga"]
    pop_size = int(gcfg["population"])
    generations = int(gcfg["generations"])
    mut_rate = float(gcfg["mutation_rate"])
    d = X_tr.shape[1]
    k = int(min(max(k, 1), d))
    cap = proxy_cap(cfg)
    Xp, yp = subsample_for_proxy(X_tr, y_tr, cap, seed)
    # Default: score on a val subsample (published runs). `proxy.full_val`
    # scores on the FULL val split, as the QUBO re-ranker does.
    if cfg["selection"].get("proxy", {}).get("full_val", False):
        Xvp, yvp = X_val, y_val
    else:
        Xvp, yvp = subsample_for_proxy(X_val, y_val, cap, seed)

    def random_mask():
        m = np.zeros(d, dtype=bool)
        m[rng.choice(d, size=k, replace=False)] = True
        return m

    def fitness(m):
        return proxy_fitness(Xp, yp, Xvp, yvp, m, cfg, seed)

    pop = [random_mask() for _ in range(pop_size)]
    scores = np.array([fitness(m) for m in pop])
    best_idx = int(np.argmax(scores))
    best_mask, best_score = pop[best_idx].copy(), scores[best_idx]

    def tournament():
        a, b = rng.integers(0, pop_size, size=2)
        return pop[a] if scores[a] >= scores[b] else pop[b]

    for _ in range(generations):
        new_pop = [best_mask.copy()]  # elitism
        while len(new_pop) < pop_size:
            p1, p2 = tournament(), tournament()
            union = np.where(p1 | p2)[0]
            child = np.zeros(d, dtype=bool)
            child[rng.choice(union, size=min(k, union.size), replace=False)] = True
            if child.sum() < k:  # pad if union was small
                child = enforce_cardinality(child, k, rng.random(d))
            if rng.random() < mut_rate:  # swap one in / one out
                on = np.where(child)[0]
                off = np.where(~child)[0]
                if on.size and off.size:
                    child[rng.choice(on)] = False
                    child[rng.choice(off)] = True
            new_pop.append(child)
        pop = new_pop
        scores = np.array([fitness(m) for m in pop])
        gen_best = int(np.argmax(scores))
        if scores[gen_best] > best_score:
            best_score, best_mask = scores[gen_best], pop[gen_best].copy()

    return best_mask, {"method": "ga", "fitness": float(best_score),
                       "n_selected": int(best_mask.sum())}


def pso(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None, shared=None):
    """Binary particle-swarm optimisation; final mask is top-k by gbest score."""
    seed = int(rng.integers(0, 2**31 - 1))
    pcfg = cfg["selection"]["pso"]
    n_part = int(pcfg["particles"])
    iters = int(pcfg["iterations"])
    w, c1, c2 = float(pcfg["w"]), float(pcfg["c1"]), float(pcfg["c2"])
    d = X_tr.shape[1]
    k = int(min(max(k, 1), d))
    cap = proxy_cap(cfg)
    Xp, yp = subsample_for_proxy(X_tr, y_tr, cap, seed)
    # Default: score on a val subsample (published runs). `proxy.full_val`
    # scores on the FULL val split, as the QUBO re-ranker does.
    if cfg["selection"].get("proxy", {}).get("full_val", False):
        Xvp, yvp = X_val, y_val
    else:
        Xvp, yvp = subsample_for_proxy(X_val, y_val, cap, seed)

    def sigmoid(v):
        return 1.0 / (1.0 + np.exp(-np.clip(v, -10, 10)))

    def topk_mask(score):
        m = np.zeros(d, dtype=bool)
        m[np.argsort(score)[::-1][:k]] = True
        return m

    def fitness(score):
        return proxy_fitness(Xp, yp, Xvp, yvp, topk_mask(score), cfg, seed)

    pos = rng.normal(0, 1, size=(n_part, d))
    vel = rng.normal(0, 0.1, size=(n_part, d))
    pbest = pos.copy()
    pbest_score = np.array([fitness(p) for p in pos])
    g_idx = int(np.argmax(pbest_score))
    gbest, gbest_score = pbest[g_idx].copy(), pbest_score[g_idx]

    for _ in range(iters):
        r1, r2 = rng.random((n_part, d)), rng.random((n_part, d))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        pos = pos + vel
        for i in range(n_part):
            s = fitness(pos[i])
            if s > pbest_score[i]:
                pbest_score[i], pbest[i] = s, pos[i].copy()
                if s > gbest_score:
                    gbest_score, gbest = s, pos[i].copy()

    mask = topk_mask(sigmoid(gbest))
    return mask, {"method": "pso", "fitness": float(gbest_score),
                  "n_selected": int(mask.sum())}
