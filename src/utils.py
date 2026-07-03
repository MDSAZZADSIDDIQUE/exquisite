"""Shared utilities: run banner, run directories, IO, timing, memory."""
from __future__ import annotations

import json
import os
import time
import tracemalloc
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import numpy as np

BANNER = r"""
======================================================================
  EXQUISITE  -  EXplainable QUantum-Inspired Selection
               for IIoT Threat Evaluation
======================================================================
"""


def print_banner(subtitle: str = "") -> None:
    print(BANNER.rstrip("\n"))
    if subtitle:
        print(f"  {subtitle}")
    print("=" * 70)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_run_dir(out_dir: str, name: str) -> str:
    run_dir = os.path.join(out_dir, f"{timestamp()}_{name}")
    os.makedirs(os.path.join(run_dir, "figures"), exist_ok=True)
    return run_dir


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


class _NpEncoder(json.JSONEncoder):
    """JSON encoder that understands NumPy scalars/arrays."""

    def default(self, obj):  # noqa: D102
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, cls=_NpEncoder)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@contextmanager
def timer():
    """Context manager yielding a callable that returns elapsed seconds."""
    start = time.perf_counter()
    elapsed = {"value": 0.0}

    def read() -> float:
        return elapsed["value"]

    try:
        yield read
    finally:
        elapsed["value"] = time.perf_counter() - start


@contextmanager
def track_peak_memory():
    """Context manager measuring peak Python allocation (MB) via tracemalloc."""
    already = tracemalloc.is_tracing()
    if not already:
        tracemalloc.start()
    tracemalloc.reset_peak()
    result = {"peak_mb": 0.0}
    try:
        yield result
    finally:
        _, peak = tracemalloc.get_traced_memory()
        result["peak_mb"] = peak / (1024 ** 2)
        if not already:
            tracemalloc.stop()


def file_size_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 ** 2)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
