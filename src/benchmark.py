"""Efficiency benchmarks -- first-class results, not footnotes.

Measures inference latency (batched + single-flow), peak Python memory during
inference, and serialized model size. Selection time is timed by the caller.
"""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np

from .models import is_xgb
from .utils import file_size_mb, track_peak_memory


def save_model(model, path: str) -> str:
    """Serialize a model; return the path actually written."""
    if is_xgb(model):
        if not path.endswith((".ubj", ".json")):
            path = path + ".ubj"
        model.save_model(path)
    else:
        import joblib
        if not path.endswith(".joblib"):
            path = path + ".joblib"
        joblib.dump(model, path)
    return path


def model_size_mb(model) -> float:
    tmp = tempfile.mkdtemp(prefix="exq_model_")
    try:
        path = save_model(model, os.path.join(tmp, "model"))
        return file_size_mb(path)
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)


def benchmark_model(model, X_te: np.ndarray, cfg: dict) -> dict:
    bcfg = cfg["benchmark"]
    warmup = int(bcfg["latency_warmup"])
    repeats = int(bcfg["latency_repeats"])
    single_repeats = int(bcfg["single_flow_repeats"])
    n = X_te.shape[0]

    for _ in range(warmup):
        model.predict(X_te[: min(256, n)])

    # Batched throughput -> ms per flow.
    batch_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(X_te)
        batch_times.append(time.perf_counter() - t0)
    batch_times = np.array(batch_times)
    ms_per_flow = float(batch_times.mean() / n * 1000.0)

    # Single-flow latency (edge worst case).
    one = X_te[:1]
    single_times = []
    for _ in range(single_repeats):
        t0 = time.perf_counter()
        model.predict(one)
        single_times.append(time.perf_counter() - t0)
    single_times = np.array(single_times) * 1000.0

    with track_peak_memory() as mem:
        model.predict(X_te[: min(4096, n)])

    return {
        "latency_ms_per_flow": ms_per_flow,
        "batch_predict_ms_mean": float(batch_times.mean() * 1000.0),
        "single_flow_ms_mean": float(single_times.mean()),
        "single_flow_ms_std": float(single_times.std()),
        "peak_ram_mb_inference": float(mem["peak_mb"]),
        "model_size_mb": model_size_mb(model),
    }
