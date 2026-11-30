"""EXQUISITE — OPTIONAL Phase-2 cross-dataset generalization (isolated).

Train on one dataset, test on another that shares a feature schema (e.g. the
NF-V2 NetFlow datasets: NF-ToN-IoT-v2 -> NF-BoT-IoT-v2), with NO retuning, and
report the generalization gap (in-domain macro-F1 minus cross-domain macro-F1).

This module is deliberately standalone: it imports from src/* but nothing in the
core pipeline imports it, so it can never break the main result.

Usage:
    python -m experiments.run_cross_dataset \
        --train-csv data/raw/NF-ToN-IoT-v2.csv \
        --test-csv  data/raw/NF-BoT-IoT-v2.csv \
        --target Attack --selector qubo --k 10
    python -m experiments.run_cross_dataset --synthetic   # runnable smoke test
"""
from __future__ import annotations

import argparse
import os
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.config import load_config, set_seeds
from src.data_loader import load_dataset
from src.preprocessing import Preprocessor
from src.selection.common import shared_stats
from src.selection.registry import get_selector
from src.train import train_classifier
from src.utils import log, make_run_dir, print_banner, save_json

# Identifier columns to drop for NF-V2 (endpoints leak domain identity).
NF_DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT"]


def _load(cfg, csv_path, target, other_label, drop_cols, seed):
    ds = deepcopy(cfg)
    ds["data"]["csv_path"] = csv_path
    ds["data"]["dataset"] = "cross"
    # Always "multiclass" mode so the loader reads `target` itself (a binary
    # 0/1 Label is simply a two-class problem); in "binary" mode the loader
    # would read binary_target_col, i.e. the *other* label column.
    ds["data"]["target_mode"] = "multiclass"
    ds["data"]["multiclass_target_col"] = target
    ds["data"]["binary_target_col"] = other_label  # dropped as the non-target label
    ds["data"]["drop_columns"] = drop_cols
    return load_dataset(ds, seed=seed)


def _make_synthetic_pair(tmp_dir, seed=0):
    """Two synthetic frames with identical schema but a domain shift."""
    from src.synthetic import make_synthetic
    a = make_synthetic(n_rows=6000, seed=seed)
    b = make_synthetic(n_rows=6000, seed=seed + 100)
    num_cols = b.select_dtypes(include=[np.number]).columns
    num_cols = [c for c in num_cols if c not in ("Attack_label",)]
    b[num_cols] = b[num_cols] * 1.15 + 0.4          # induce a generalization gap
    pa = os.path.join(tmp_dir, "domain_A.csv")
    pb = os.path.join(tmp_dir, "domain_B.csv")
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    drop = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4",
            "tcp.srcport", "tcp.dstport"]
    return pa, pb, "Attack_type", "Attack_label", drop


def main():
    parser = argparse.ArgumentParser(description="EXQUISITE cross-dataset eval")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--train-csv")
    parser.add_argument("--test-csv")
    parser.add_argument("--target", default="Attack")
    parser.add_argument("--selector", default="qubo")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate a synthetic shifted pair (smoke test).")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg["run"]["seed"]
    set_seeds(seed)
    print_banner("Cross-dataset generalization (optional Phase 2)")
    run_dir = make_run_dir(cfg["run"]["out_dir"], "cross_dataset")

    if args.synthetic:
        train_csv, test_csv, target, other_label, drop_cols = \
            _make_synthetic_pair(run_dir, seed)
    else:
        if not (args.train_csv and args.test_csv):
            parser.error("Provide --train-csv and --test-csv, or use --synthetic.")
        train_csv, test_csv, target = args.train_csv, args.test_csv, args.target
        other_label = "Label" if target != "Label" else "Attack"  # NF-V2 label pair
        drop_cols = NF_DROP

    Xtr_full, ytr_full, meta_tr = _load(cfg, train_csv, target, other_label,
                                        drop_cols, seed)
    Xte_full, yte_full, meta_te = _load(cfg, test_csv, target, other_label,
                                        drop_cols, seed)

    # Shared schema = intersection of feature columns.
    common = sorted(set(Xtr_full.columns) & set(Xte_full.columns))
    if not common:
        raise ValueError("Datasets share no feature columns; schema mismatch.")
    Xtr_full, Xte_full = Xtr_full[common], Xte_full[common]
    log(f"Shared feature schema: {len(common)} columns.")

    # Keep only classes the train domain knows about.
    train_classes = set(ytr_full.unique())
    keep = yte_full.isin(train_classes)
    Xte_full, yte_full = Xte_full[keep], yte_full[keep]

    # In-domain train/val/test split of the TRAIN domain (leakage-safe).
    idx = np.arange(len(Xtr_full))
    tv, te_in = train_test_split(idx, test_size=0.2, random_state=seed,
                                 stratify=ytr_full.values)
    tr, va = train_test_split(tv, test_size=0.25, random_state=seed,
                              stratify=ytr_full.values[tv])

    pre = Preprocessor(scaler=cfg["preprocess"]["scaler"]).fit(
        Xtr_full.iloc[tr], ytr_full.iloc[tr])
    X_tr = pre.transform(Xtr_full.iloc[tr]); y_tr = pre.transform_labels(ytr_full.iloc[tr])
    X_va = pre.transform(Xtr_full.iloc[va]); y_va = pre.transform_labels(ytr_full.iloc[va])
    X_in = pre.transform(Xtr_full.iloc[te_in]); y_in = pre.transform_labels(ytr_full.iloc[te_in])
    X_cross = pre.transform(Xte_full); y_cross = pre.transform_labels(yte_full)

    n_classes = len(pre.classes_)
    shared = shared_stats(X_tr, y_tr, pre.discrete_mask_, cfg, seed)
    rng = np.random.default_rng(seed)
    mask, info = get_selector(args.selector)(
        X_tr, y_tr, X_va, y_va, args.k, cfg, rng,
        discrete_mask=pre.discrete_mask_, shared=shared)

    model, _ = train_classifier(cfg, n_classes, seed, X_tr, y_tr, X_va, y_va, mask)
    f1_in = float(f1_score(y_in, model.predict(X_in[:, mask]), average="macro",
                           zero_division=0))
    f1_cross = float(f1_score(y_cross, model.predict(X_cross[:, mask]),
                              average="macro", zero_division=0))

    result = {
        "train_csv": train_csv, "test_csv": test_csv, "target": target,
        "selector": args.selector, "k": int(args.k),
        "n_features": int(mask.sum()), "n_shared_features": len(common),
        "selected_features": [pre.feature_names_[i] for i in np.where(mask)[0]],
        "in_domain_macro_f1": f1_in,
        "cross_domain_macro_f1": f1_cross,
        "generalization_gap": f1_in - f1_cross,
        "solver": info.get("solver", ""),
    }
    save_json(result, os.path.join(run_dir, "cross_dataset_result.json"))

    print_banner("CROSS-DATASET RESULT")
    print(f"  in-domain  macro-F1: {f1_in:.4f}")
    print(f"  cross      macro-F1: {f1_cross:.4f}")
    print(f"  generalization gap : {f1_in - f1_cross:.4f}")
    print(f"  artifacts: {run_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
