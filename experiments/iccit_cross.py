"""EXQUISITE — cross-dataset generalization study for the ICCIT 2026 revision.

Train on one NetFlow-v2 dataset, test on another with the same 43-feature
schema, with no retuning. Each dataset is loaded once (stratified subsample);
then for every seed, every selector and every budget k we select features on
the TRAIN domain only, train XGBoost, and report macro-F1 on (a) a held-out
split of the train domain and (b) the whole other domain. The task is binary
(Label: benign vs attack), the only label both datasets define identically,
and each dataset is sampled class-balanced (see load_nf_balanced).

Usage (repo root):
    python -m experiments.iccit_cross --a NF-ToN-IoT-v2.csv --b NF-BoT-IoT-v2.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from experiments.run_cross_dataset import NF_DROP
from src.config import load_config, set_seeds
from src.preprocessing import Preprocessor
from src.selection.common import shared_stats
from src.selection.registry import get_selector
from src.train import train_classifier
from src.utils import log, make_run_dir, save_json

SELECTORS = ["all_features", "mi_topk", "model_topk", "rfe", "qubo"]
METHOD_ID = {"all_features": 0, "mi_topk": 1, "model_topk": 2, "rfe": 3, "qubo": 6}


def load_nf_balanced(path: str, per_class: int, seed: int):
    """Class-balanced benign/attack sample of a NetFlow-v2 CSV.

    The NF-v2 datasets are extremely imbalanced (NF-BoT-IoT-v2 is 99.6%
    attack), so a proportional subsample can leave a single class. We instead
    draw up to `per_class` de-duplicated flows of each Label value. Endpoint
    identifiers (IPs, ports) and the multiclass Attack column are dropped.
    """
    from pyarrow import csv as pacsv

    table = pacsv.read_csv(path)
    keep = [c for c in table.column_names if c not in NF_DROP + ["Attack"]]
    table = table.select(keep)
    rng = np.random.default_rng(seed)
    labels = table["Label"].to_numpy()
    parts = []
    for value in (0, 1):
        idx = np.flatnonzero(labels == value)
        # Oversample 10x before de-duplication so `per_class` unique flows
        # survive, without materializing tens of millions of rows in pandas.
        take = rng.choice(idx, size=min(len(idx), 10 * per_class), replace=False)
        sub = table.take(np.sort(take)).to_pandas().drop_duplicates()
        n = min(per_class, len(sub))
        parts.append(sub.sample(n=n, random_state=seed))
        log(f"{os.path.basename(path)}: Label={value} kept {n} unique flows "
            f"(from {len(sub)} unique in a {len(take)}-row draw of {len(idx)})")
    del table
    df = pd.concat(parts, ignore_index=True)
    y = df.pop("Label").astype(str)
    # NetFlow counters reach ~1.8e19, which overflows float32 downstream; a
    # signed log1p keeps their order and makes them representable.
    num = df.select_dtypes(include=[np.number]).columns
    vals = df[num].to_numpy(dtype=np.float64)
    df[num] = np.sign(vals) * np.log1p(np.abs(vals))
    return df, y


def one_direction(cfg, Xa, ya, Xb, yb, seeds, ks, tag):
    rows = []
    common = sorted(set(Xa.columns) & set(Xb.columns))
    Xa, Xb = Xa[common], Xb[common]
    keep = yb.isin(set(ya.unique()))
    Xb, yb = Xb[keep], yb[keep]
    for seed in seeds:
        set_seeds(seed)
        idx = np.arange(len(Xa))
        tv, te = train_test_split(idx, test_size=0.2, random_state=seed,
                                  stratify=ya.values)
        tr, va = train_test_split(tv, test_size=0.25, random_state=seed,
                                  stratify=ya.values[tv])
        pre = Preprocessor(scaler=cfg["preprocess"]["scaler"]).fit(
            Xa.iloc[tr], ya.iloc[tr])
        X_tr, y_tr = pre.transform(Xa.iloc[tr]), pre.transform_labels(ya.iloc[tr])
        X_va, y_va = pre.transform(Xa.iloc[va]), pre.transform_labels(ya.iloc[va])
        X_in, y_in = pre.transform(Xa.iloc[te]), pre.transform_labels(ya.iloc[te])
        X_x, y_x = pre.transform(Xb), pre.transform_labels(yb)
        n_classes = len(pre.classes_)
        shared = shared_stats(X_tr, y_tr, pre.discrete_mask_, cfg, seed)
        for method in SELECTORS:
            for k in ([X_tr.shape[1]] if method == "all_features" else ks):
                rng = np.random.default_rng([seed, METHOD_ID[method], k])
                mask, _ = get_selector(method)(
                    X_tr, y_tr, X_va, y_va, k, cfg, rng,
                    discrete_mask=pre.discrete_mask_, shared=shared)
                model, _ = train_classifier(cfg, n_classes, seed, X_tr, y_tr,
                                            X_va, y_va, mask)
                f_in = f1_score(y_in, model.predict(X_in[:, mask]), average="macro")
                f_x = f1_score(y_x, model.predict(X_x[:, mask]), average="macro")
                rows.append({"direction": tag, "seed": seed, "selector": method,
                             "k": int(mask.sum()), "in_domain_macro_f1": f_in,
                             "cross_domain_macro_f1": f_x, "gap": f_in - f_x,
                             "selected": "|".join(pre.feature_names_[i]
                                                  for i in np.where(mask)[0])})
                log(f"{tag} seed={seed} {method:12s} k={int(mask.sum()):2d} "
                    f"in={f_in:.4f} cross={f_x:.4f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--config", default="configs/edge_iiot.yaml")
    ap.add_argument("--seeds", default="42,1337,2026,7,123")
    ap.add_argument("--ks", default="5,10,15")
    ap.add_argument("--max-rows", type=int, default=100000)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides + [f"data.max_rows={args.max_rows}"])
    seeds = [int(s) for s in args.seeds.split(",")]
    ks = [int(k) for k in args.ks.split(",")]
    run_dir = make_run_dir(cfg["run"]["out_dir"], cfg["run"]["name"])
    seed0 = cfg["run"]["seed"]

    per_class = args.max_rows // 2
    Xa, ya = load_nf_balanced(args.a, per_class, seed0)
    Xb, yb = load_nf_balanced(args.b, per_class, seed0)
    na = os.path.basename(args.a).replace(".csv", "")
    nb = os.path.basename(args.b).replace(".csv", "")

    rows = one_direction(cfg, Xa, ya, Xb, yb, seeds, ks, f"{na}->{nb}")
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "cross.csv"), index=False)
    rows += one_direction(cfg, Xb, yb, Xa, ya, seeds, ks, f"{nb}->{na}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "cross.csv"), index=False)

    agg = (df.groupby(["direction", "selector", "k"])
             [["in_domain_macro_f1", "cross_domain_macro_f1", "gap"]]
             .agg(["mean", "std"]).reset_index())
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    agg.to_csv(os.path.join(run_dir, "cross_aggregated.csv"), index=False)
    save_json({"seeds": seeds, "ks": ks, "max_rows": args.max_rows,
               "datasets": [na, nb]}, os.path.join(run_dir, "cross_meta.json"))
    pd.set_option("display.width", 200)
    print(agg.to_string(index=False))
    print("artifacts:", run_dir)


if __name__ == "__main__":
    main()
