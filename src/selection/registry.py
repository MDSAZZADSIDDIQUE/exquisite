"""Selector registry -- maps config names to a uniform select() callable."""
from __future__ import annotations

from . import baselines, qiea, qubo

_SELECTORS = {
    "all_features": baselines.all_features,
    "mi_topk": baselines.mi_topk,
    "model_topk": baselines.model_topk,
    "rfe": baselines.rfe,
    "ga": baselines.ga,
    "pso": baselines.pso,
    "qubo": qubo.select,
    "qiea": qiea.select,
}

# Selectors whose result does not depend on k (reported once per seed).
K_INVARIANT = {"all_features"}


def get_selector(name: str):
    if name not in _SELECTORS:
        raise KeyError(f"Unknown selector '{name}'. Known: {sorted(_SELECTORS)}")
    return _SELECTORS[name]


def available() -> list[str]:
    return sorted(_SELECTORS)
