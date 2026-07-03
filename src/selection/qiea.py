"""Optional quantum-inspired evolutionary algorithm (QIEA) selector.

Population of Q-bit individuals: each feature j carries an angle theta_j whose
amplitude gives P(bit_j = 1) = sin^2(theta_j). Each generation we OBSERVE the
Q-bits into binary masks, score them with the proxy classifier, then nudge every
individual toward the best one via rotation gates. Gated behind selection.qiea.enabled;
not required for the core result.
"""
from __future__ import annotations

import numpy as np

from .common import enforce_cardinality, proxy_cap, proxy_fitness, subsample_for_proxy

_HALF_PI = np.pi / 2.0


def select(X_tr, y_tr, X_val, y_val, k, cfg, rng, discrete_mask=None, shared=None):
    seed = int(rng.integers(0, 2**31 - 1))
    qcfg = cfg["selection"]["qiea"]
    pop = int(qcfg["population"])
    generations = int(qcfg["generations"])
    angle = float(qcfg["rotation_angle"])
    d = X_tr.shape[1]
    k = int(min(max(k, 1), d))
    lam = 0.05  # sparsity penalty toward target k
    cap = proxy_cap(cfg)
    Xp, yp = subsample_for_proxy(X_tr, y_tr, cap, seed)
    Xvp, yvp = subsample_for_proxy(X_val, y_val, cap, seed)

    # Start every Q-bit at prob 0.5 (theta = pi/4) with mild jitter.
    theta = np.full((pop, d), _HALF_PI / 2.0) + rng.normal(0, 0.05, size=(pop, d))
    theta = np.clip(theta, 0.0, _HALF_PI)

    def observe(t):
        probs = np.sin(t) ** 2
        return (rng.random(t.shape) < probs)

    def score(mask):
        if mask.sum() == 0:
            return -1.0
        return (proxy_fitness(Xp, yp, Xvp, yvp, mask, cfg, seed)
                - lam * abs(int(mask.sum()) - k) / d)

    best_mask, best_score = None, -np.inf
    for _ in range(generations):
        obs = observe(theta)
        scores = np.array([score(obs[i]) for i in range(pop)])
        gen_best = int(np.argmax(scores))
        if scores[gen_best] > best_score:
            best_score, best_mask = scores[gen_best], obs[gen_best].copy()

        # Rotate each Q-bit toward the global best individual's bits.
        target = best_mask.astype(float)              # 1 -> raise prob, 0 -> lower
        direction = np.where(target[None, :] > 0.5, 1.0, -1.0)
        theta = np.clip(theta + angle * direction, 0.0, _HALF_PI)

    prob_best = np.sin(theta.mean(axis=0)) ** 2
    mask = enforce_cardinality(best_mask, k, prob_best)
    return mask, {"method": "qiea", "fitness": float(best_score),
                  "n_selected": int(mask.sum())}
