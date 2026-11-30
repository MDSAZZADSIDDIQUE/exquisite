"""Memory-safe dataset loading.

Never loads the full raw CSV into RAM. A two-pass, chunked, stratified loader:

  Pass 1 -- read ONLY the target column in chunks to count class frequencies,
            then drop ultra-rare classes and compute a global keep-fraction so
            the final frame stays under ``max_rows`` while preserving class
            proportions.
  Pass 2 -- read full chunks, stratified-subsample each chunk by that fraction,
            drop leakage/identifier columns, downcast numerics, accumulate.

Returns clean (X, y) plus metadata. NO scaling/encoding/MI happens here -- that
all lives in preprocessing.py and is fit on the train split only (leakage-safe).
"""
from __future__ import annotations

import os
from collections import Counter

import numpy as np
import pandas as pd

from . import synthetic


def _target_columns(cfg: dict) -> tuple[str, str | None]:
    """Return (target_col, other_label_col_to_drop)."""
    data = cfg["data"]
    if data["target_mode"] == "binary":
        return data["binary_target_col"], data.get("multiclass_target_col")
    return data["multiclass_target_col"], data.get("binary_target_col")


def _resolve_csv(cfg: dict) -> str:
    """Locate the CSV; generate a synthetic one if requested and missing."""
    data = cfg["data"]
    path = data["csv_path"]
    if os.path.exists(path):
        return path
    is_synth = data.get("dataset") == "synthetic" or data.get("synthetic_fallback")
    if is_synth:
        from .utils import log
        log(f"CSV not found at {path}; generating synthetic dataset "
            f"({data.get('synthetic_rows', 40000)} rows).")
        synthetic.write_synthetic_csv(
            path, n_rows=data.get("synthetic_rows", 40000), seed=cfg["run"]["seed"]
        )
        return path
    raise FileNotFoundError(
        f"Dataset CSV not found at '{path}'. Place the ML-ready CSV there "
        f"(see README), or set data.synthetic_fallback=true for a smoke run."
    )


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink numeric dtypes in place-ish (objects handled after concat)."""
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            df[col] = s.astype(np.float32)
        elif pd.api.types.is_integer_dtype(s):
            df[col] = pd.to_numeric(s, downcast="integer")
    return df


def _drop_known_columns(df: pd.DataFrame, drop_cols: list[str],
                        other_label: str | None) -> pd.DataFrame:
    to_drop = [c for c in drop_cols if c in df.columns]
    to_drop += [c for c in df.columns if str(c).startswith("Unnamed")]
    if other_label and other_label in df.columns:
        to_drop.append(other_label)
    if to_drop:
        df = df.drop(columns=list(dict.fromkeys(to_drop)))
    return df


_WHOLE_FILE_LIMIT = 1_000_000_000  # bytes; larger files are streamed


def _iter_chunks(path: str, chunk_size: int, engine: str = "c", usecols=None):
    """Yield consecutive DataFrame chunks of exactly ``chunk_size`` rows.

    engine="c" is pandas' chunked C parser (the original behaviour).
    engine="pyarrow" works around environments where the C parser crashes
    (seen on a Colab Python 3.13 image): files under 1 GB are read whole and
    sliced, larger ones are streamed and re-sliced. Either way the row chunks
    are identical to the C parser's, so chunk-seeded subsampling is unchanged.
    """
    if engine == "c":
        yield from pd.read_csv(path, usecols=usecols, chunksize=chunk_size,
                               low_memory=False)
        return
    if engine != "pyarrow":
        raise ValueError(f"Unknown csv_engine '{engine}' (use 'c' or 'pyarrow').")
    if os.path.getsize(path) < _WHOLE_FILE_LIMIT:
        df = pd.read_csv(path, usecols=usecols, engine="pyarrow")
        for start in range(0, len(df), chunk_size):
            yield df.iloc[start:start + chunk_size].copy()
        return
    from pyarrow import csv as pacsv
    convert = pacsv.ConvertOptions(include_columns=usecols) if usecols else None
    reader = pacsv.open_csv(path, convert_options=convert,
                            read_options=pacsv.ReadOptions(block_size=1 << 26))
    buf: list[pd.DataFrame] = []
    n_buf = 0
    for batch in reader:
        buf.append(batch.to_pandas())
        n_buf += batch.num_rows
        while n_buf >= chunk_size:
            joined = pd.concat(buf, ignore_index=True)
            yield joined.iloc[:chunk_size].copy()
            rest = joined.iloc[chunk_size:]
            buf, n_buf = [rest], len(rest)
    if n_buf:
        yield pd.concat(buf, ignore_index=True)


def load_dataset(cfg: dict, seed: int | None = None) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Load (X, y, meta) in a memory-safe, stratified way."""
    from .utils import log

    data = cfg["data"]
    # A pickled (X, y, meta) from an earlier load_dataset call. The C parser
    # infers dtypes per chunk while pyarrow infers them per file, which changes
    # de-duplication; shipping the C-parser result keeps runs on hosts where
    # the C parser crashes identical to the published ones.
    if data.get("preloaded"):
        X, y, meta = pd.read_pickle(data["preloaded"])
        log(f"Loaded preloaded dataset {data['preloaded']}: X={X.shape}.")
        return X, y, meta
    seed = cfg["run"]["seed"] if seed is None else seed
    path = _resolve_csv(cfg)
    target, other_label = _target_columns(cfg)
    if other_label == target:  # never drop the target as the "other" label
        other_label = None
    chunk_size = int(data["chunk_size"])
    max_rows = int(data["max_rows"])
    min_class = int(data["min_class_count"])

    header = pd.read_csv(path, nrows=0).columns.tolist()
    if target not in header:
        raise KeyError(f"Target column '{target}' not in CSV. Columns: {header[:10]}...")

    engine = data.get("csv_engine", "c")

    # ---- Pass 1: class frequencies (read only the target column) -------------
    counts: Counter = Counter()
    for chunk in _iter_chunks(path, chunk_size, engine, usecols=[target]):
        counts.update(chunk[target].dropna().astype(str).value_counts().to_dict())

    kept = {cls: n for cls, n in counts.items() if n >= min_class}
    dropped_classes = {cls: n for cls, n in counts.items() if n < min_class}
    if not kept:
        raise ValueError("All classes fell below min_class_count; lower the threshold.")
    total_kept = sum(kept.values())
    keep_frac = min(1.0, max_rows / total_kept)
    log(f"Pass 1: {len(counts)} classes, {total_kept} usable rows; "
        f"keep_frac={keep_frac:.4f}; dropped rare classes={list(dropped_classes)}")

    # ---- Pass 2: stratified chunk subsampling --------------------------------
    kept_set = set(kept)
    parts: list[pd.DataFrame] = []
    for i, chunk in enumerate(_iter_chunks(path, chunk_size, engine)):
        chunk = chunk.dropna(subset=[target])
        chunk[target] = chunk[target].astype(str)
        chunk = chunk[chunk[target].isin(kept_set)]
        if chunk.empty:
            continue
        if keep_frac < 1.0:
            chunk = (chunk.groupby(target, group_keys=False)
                     .sample(frac=keep_frac, random_state=seed + i))
        chunk = _drop_known_columns(chunk, data["drop_columns"], other_label)
        chunk = _downcast(chunk)
        parts.append(chunk)

    df = pd.concat(parts, ignore_index=True)
    del parts
    df = df.drop_duplicates().reset_index(drop=True)

    # Drop feature rows with any NaN (keeps selectors/MI well-defined).
    feature_cols = [c for c in df.columns if c != target]
    before = len(df)
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    if before - len(df):
        log(f"Dropped {before - len(df)} rows with NaN features.")

    # Final stratified trim if rounding pushed us over the cap.
    if len(df) > max_rows:
        df = (df.groupby(target, group_keys=False)
              .sample(frac=max_rows / len(df), random_state=seed)
              .reset_index(drop=True))

    # Object columns -> category (after concat so categories union cleanly).
    for col in df.columns:
        if col != target and df[col].dtype == object:
            df[col] = df[col].astype("category")

    y = df[target].astype(str)
    X = df.drop(columns=[target])

    meta = {
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "classes": sorted(y.unique().tolist()),
        "n_classes": int(y.nunique()),
        "class_counts": y.value_counts().to_dict(),
        "dropped_rare_classes": dropped_classes,
        "categorical_features": [c for c in X.columns
                                 if str(X[c].dtype) == "category"],
        "target": target,
        "target_mode": data["target_mode"],
        "source_csv": path,
    }
    log(f"Loaded X={X.shape}, classes={meta['n_classes']} "
        f"({len(meta['categorical_features'])} categorical features).")
    return X, y, meta
