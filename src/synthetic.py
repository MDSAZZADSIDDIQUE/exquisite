"""Synthetic Edge-IIoTset-like generator.

This is a TESTING UTILITY, not part of the scientific claim. It lets the whole
pipeline (load -> split -> select -> train -> evaluate -> explain) run end-to-end
without the real dataset, and gives the leakage test and smoke run real structure
to chew on:

  * informative numeric features (class-separable signal),
  * redundant numeric features (linear combos -> high correlation; this is what
    the QUBO redundancy term is supposed to prune),
  * pure-noise numeric features,
  * a couple of categorical features,
  * identifier/leakage columns (IPs, ports, timestamps) that the loader drops,
  * both an Attack_type (multiclass) and Attack_label (binary) target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# Plausible Edge-IIoTset-style numeric feature names (28 of them).
_NUMERIC_NAMES = [
    "icmp.checksum", "icmp.seq_le", "tcp.ack", "tcp.connection.fin",
    "tcp.connection.rst", "tcp.connection.syn", "tcp.connection.synack",
    "tcp.flags", "tcp.flags.ack", "tcp.len", "tcp.seq", "udp.stream",
    "udp.time_delta", "dns.qry.name.len", "dns.qry.qu", "dns.retransmission",
    "mqtt.conflag.cleansess", "mqtt.hdrflags", "mqtt.len", "mqtt.msgtype",
    "mqtt.proto_len", "mqtt.topic_len", "mqtt.ver", "http.content_length",
    "http.response", "arp.hw.size", "arp.opcode", "icmp.unused",
]

_ATTACK_TYPES = [
    "Normal", "DDoS_UDP", "DDoS_ICMP", "SQL_injection",
    "Password", "Port_Scanning", "Backdoor", "Ransomware",
]

# Identifier / leakage columns a careless pipeline would memorise.
_LEAKAGE_COLS = [
    "frame.time", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "tcp.srcport", "tcp.dstport",
]


def make_synthetic(n_rows: int = 40000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic Edge-IIoTset-like dataframe."""
    rng = np.random.default_rng(seed)
    n_features = len(_NUMERIC_NAMES)  # 28

    # Class-imbalanced (Normal dominates), like real IIoT traffic.
    weights = np.array([0.40, 0.12, 0.10, 0.08, 0.09, 0.08, 0.07, 0.06])
    weights = (weights / weights.sum()).tolist()

    X, y = make_classification(
        n_samples=n_rows,
        n_features=n_features,
        n_informative=12,
        n_redundant=6,     # linear combinations -> correlated (QUBO should prune)
        n_repeated=2,      # exact copies -> maximally redundant
        n_classes=len(_ATTACK_TYPES),
        n_clusters_per_class=1,
        weights=weights,
        flip_y=0.01,
        class_sep=1.3,
        random_state=seed,
    )

    df = pd.DataFrame(X.astype(np.float32), columns=_NUMERIC_NAMES)

    # Two categorical features; one carries mild class signal.
    methods = np.array(["GET", "POST", "PUT", "NONE"])
    method_idx = (y + rng.integers(0, 2, size=n_rows)) % len(methods)
    df["http.request.method"] = methods[method_idx]
    df["mqtt.protoname"] = np.where(
        rng.random(n_rows) < 0.5, "MQTT", "0"
    )

    # Identifier / leakage columns (random; carry no honest signal).
    df["frame.time"] = pd.to_datetime(
        rng.integers(1_600_000_000, 1_600_100_000, size=n_rows), unit="s"
    ).astype(str)
    df["ip.src_host"] = [f"192.168.{a}.{b}" for a, b in
                         rng.integers(0, 255, size=(n_rows, 2))]
    df["ip.dst_host"] = [f"10.0.{a}.{b}" for a, b in
                         rng.integers(0, 255, size=(n_rows, 2))]
    df["arp.src.proto_ipv4"] = [f"172.16.{a}.{b}" for a, b in
                                rng.integers(0, 255, size=(n_rows, 2))]
    df["tcp.srcport"] = rng.integers(1024, 65535, size=n_rows)
    df["tcp.dstport"] = rng.integers(1, 1024, size=n_rows)

    # Targets.
    attack_type = np.array(_ATTACK_TYPES)[y]
    df["Attack_type"] = attack_type
    df["Attack_label"] = (attack_type != "Normal").astype(np.int64)

    # Shuffle rows so order carries no information.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def write_synthetic_csv(path: str, n_rows: int = 40000, seed: int = 42) -> str:
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    make_synthetic(n_rows=n_rows, seed=seed).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic Edge-IIoTset CSV")
    parser.add_argument("--out", default="data/raw/edge_iiot_synthetic.csv")
    parser.add_argument("--rows", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = write_synthetic_csv(args.out, n_rows=args.rows, seed=args.seed)
    print(f"Wrote synthetic dataset -> {out}")
