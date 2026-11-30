"""EXQUISITE — feature-acquisition cost of a selected subset.

For each selector at a given budget k (subset taken from the main matrix's
selected_features_all.json), measures on the raw Edge-IIoTset CSV:
  * telemetry bytes per flow: mean CSV-encoded size of the selected attributes
    (what a sensor would serialize and ship per flow)
  * parse time per flow: wall-clock time for pandas to parse just those columns
    from CSV text, a proxy for the per-flow feature-extraction overhead
  * in-memory feature-vector bytes per flow (float32)

Usage:
    python -m experiments.telemetry --run results/<run> --k 15 \
        --csv "data/raw/.../ML-EdgeIIoT-dataset.csv" --out telemetry.json
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sel = json.load(open(os.path.join(args.run, "selected_features_all.json")))
    seed0 = sorted({key.split("|")[0] for key in sel})[0]
    subsets = {}
    for key, names in sel.items():
        seed, method, k = key.split("|")
        if seed != seed0:
            continue
        if method == "all_features" or int(k) == args.k:
            subsets[method] = names

    raw = pd.read_csv(args.csv, nrows=args.rows, low_memory=False, dtype=str)
    result = {"k": args.k, "seed": int(seed0), "rows": len(raw), "selectors": {}}
    for method, cols in subsets.items():
        cols = [c for c in cols if c in raw.columns]
        text = raw[cols].to_csv(index=False, header=False)
        n_bytes = len(text.encode("utf-8"))
        times = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            pd.read_csv(io.StringIO(text), header=None, low_memory=False)
            times.append(time.perf_counter() - t0)
        result["selectors"][method] = {
            "n_features": len(cols),
            "telemetry_bytes_per_flow": n_bytes / len(raw),
            "parse_us_per_flow": float(np.median(times)) / len(raw) * 1e6,
            "vector_bytes_per_flow_float32": 4 * len(cols),
        }
    json.dump(result, open(args.out, "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
