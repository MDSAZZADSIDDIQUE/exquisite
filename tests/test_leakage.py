"""Leakage-safety tests -- the #1 rejection cause in this subfield.

These assert the protocol in src/preprocessing.py:
  * split happens first and is deterministic + a clean partition,
  * scaler/encoder/label-encoder are fit on TRAIN rows only,
  * transforming val/test never refits any statistic,
  * SMOTE only ever touches the train split.
"""
import numpy as np
import pytest

from src import data_loader, synthetic
from src.config import load_config
from src.preprocessing import Preprocessor, make_splits, resample_train


@pytest.fixture(scope="module")
def cfg():
    return load_config(overrides=[
        "data.dataset=synthetic",
        "data.target_mode=multiclass",
        "data.max_rows=3000",
        "data.min_class_count=20",
        "preprocess.scaler=standard",
        "run.seed=42",
    ])


@pytest.fixture(scope="module")
def xy():
    df = synthetic.make_synthetic(n_rows=3000, seed=42)
    y = df["Attack_type"].astype(str).reset_index(drop=True)
    X = df.drop(columns=["Attack_type", "Attack_label"]).reset_index(drop=True)
    return X, y


def test_split_is_deterministic(cfg, xy):
    X, y = xy
    s1 = make_splits(X, y, cfg, seed=42, persist=False)
    s2 = make_splits(X, y, cfg, seed=42, persist=False)
    for key in ("train_idx", "val_idx", "test_idx"):
        assert np.array_equal(s1[key], s2[key])
    s3 = make_splits(X, y, cfg, seed=7, persist=False)
    assert not np.array_equal(s1["train_idx"], s3["train_idx"])


def test_splits_are_a_clean_partition(cfg, xy):
    X, y = xy
    s = make_splits(X, y, cfg, seed=42, persist=False)
    tr, va, te = s["train_idx"], s["val_idx"], s["test_idx"]
    # Disjoint.
    assert set(tr).isdisjoint(va)
    assert set(tr).isdisjoint(te)
    assert set(va).isdisjoint(te)
    # Cover every row exactly once.
    union = np.sort(np.concatenate([tr, va, te]))
    assert np.array_equal(union, np.arange(len(X)))
    # Roughly 60/20/20.
    assert abs(len(te) / len(X) - 0.2) < 0.02
    assert abs(len(va) / len(X) - 0.2) < 0.02


def test_every_class_present_in_every_split(cfg, xy):
    X, y = xy
    s = make_splits(X, y, cfg, seed=42, persist=False)
    full = set(y.unique())
    for key in ("train_idx", "val_idx", "test_idx"):
        assert set(y.iloc[s[key]].unique()) == full


def test_scaler_and_encoder_fit_on_train_only(cfg, xy):
    X, y = xy
    s = make_splits(X, y, cfg, seed=42, persist=False)
    pre = Preprocessor(scaler="standard").fit(s["X_train"], s["y_train"])

    # Statistic was computed from exactly the train rows (numeric columns only).
    assert pre.n_fit_rows_ == len(s["train_idx"])
    train_enc = pre._encode_frame(s["X_train"])
    np.testing.assert_allclose(
        pre.scaler_.mean_, train_enc[:, pre.num_idx_].mean(axis=0), rtol=1e-4)

    # Transforming val/test must NOT refit the scaler.
    mean_before = pre.scaler_.mean_.copy()
    scale_before = pre.scaler_.scale_.copy()
    _ = pre.transform(s["X_val"])
    _ = pre.transform(s["X_test"])
    assert np.array_equal(pre.scaler_.mean_, mean_before)
    assert np.array_equal(pre.scaler_.scale_, scale_before)


def test_train_stats_differ_from_full_data_stats(cfg, xy):
    """If stats were (wrongly) computed on the full set they'd match full-data stats."""
    X, y = xy
    s = make_splits(X, y, cfg, seed=42, persist=False)
    pre_train = Preprocessor(scaler="standard").fit(s["X_train"], s["y_train"])
    pre_full = Preprocessor(scaler="standard").fit(X, y)
    assert not np.allclose(pre_train.scaler_.mean_, pre_full.scaler_.mean_, atol=1e-6)


def test_transform_before_fit_raises(xy):
    X, _ = xy
    with pytest.raises(RuntimeError):
        Preprocessor().transform(X)


def test_label_encoder_is_train_scoped(cfg, xy):
    X, y = xy
    s = make_splits(X, y, cfg, seed=42, persist=False)
    pre = Preprocessor().fit(s["X_train"], s["y_train"])
    # Stratified split => every test label is known to the train-fit encoder.
    assert set(y.iloc[s["test_idx"]].unique()).issubset(set(pre.classes_))
    yt = pre.transform_labels(s["y_test"])
    assert yt.min() >= 0 and yt.max() < len(pre.classes_)


def test_smote_touches_train_only(cfg, xy):
    X, y = xy
    cfg_smote = load_config(overrides=[
        "data.dataset=synthetic", "data.target_mode=multiclass",
        "preprocess.scaler=standard", "preprocess.resample=smote",
    ])
    s = make_splits(X, y, cfg_smote, seed=42, persist=False)
    pre = Preprocessor().fit(s["X_train"], s["y_train"])
    X_tr = pre.transform(s["X_train"])
    y_tr = pre.transform_labels(s["y_train"])

    X_val = pre.transform(s["X_val"])
    val_rows_before = X_val.shape[0]

    X_res, y_res = resample_train(X_tr, y_tr, cfg_smote, seed=42)
    # Train grew and is (near-)balanced; val is untouched by resampling.
    assert X_res.shape[0] >= X_tr.shape[0]
    counts = np.bincount(y_res)
    assert counts.max() - counts.min() <= 1
    assert pre.transform(s["X_val"]).shape[0] == val_rows_before


def test_loader_drops_identifier_columns(tmp_path):
    csv = tmp_path / "syn.csv"
    synthetic.write_synthetic_csv(str(csv), n_rows=2500, seed=1)
    cfg = load_config(overrides=[
        "data.dataset=synthetic",
        f"data.csv_path={csv.as_posix()}",
        "data.target_mode=multiclass",
        "data.max_rows=2000",
        "data.min_class_count=20",
        "data.drop_columns=[frame.time, ip.src_host, ip.dst_host, "
        "arp.src.proto_ipv4, tcp.srcport, tcp.dstport]",
    ])
    X, y, meta = data_loader.load_dataset(cfg, seed=1)
    for col in ["frame.time", "ip.src_host", "ip.dst_host",
                "arp.src.proto_ipv4", "tcp.srcport", "tcp.dstport"]:
        assert col not in X.columns
    # The non-target label column is dropped automatically.
    assert "Attack_label" not in X.columns
    assert len(X) <= 2000
    assert meta["n_classes"] >= 2
