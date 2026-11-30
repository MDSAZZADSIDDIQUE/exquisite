"""EXQUISITE — all experiments for the ICCIT 2026 revision, in one job.

Steps (each writes its own results/<timestamp>_<name>/ directory):
  1. main      full selector matrix over SEEDS (10 seeds)
  2. ablation  all 8 on/off combinations of the three enhancements, qubo only,
               same seeds (2^3 design: each enhancement alone, each one removed,
               none, all)
  3. telemetry feature-acquisition cost at the flagship k
  4. stats     CIs, paired significance tests, ablation table, efficiency table

Designed to run unattended on a Colab VM; progress goes to stdout. Steps whose
output already exists are skipped, so the job can be restarted.

Usage (from the repo root):
    python -m experiments.iccit_job [--smoke]
"""
from __future__ import annotations

import argparse
import glob
import itertools
import os
import subprocess
import sys
import time

SEEDS = [42, 1337, 2026, 7, 123, 314, 777, 1001, 2718, 9999]
CONFIG = "configs/edge_iiot.yaml"
CSV = ("data/raw/Edge-IIoTset dataset/Selected dataset for ML and DL/"
       "ML-EdgeIIoT-dataset.csv")

ABLATION = {
    "rel": {"mi": ["selection.qubo.relevance_source=mi"],
            "hybrid": ["selection.qubo.relevance_source=hybrid"]},
    "red": {"corr": ["selection.qubo.redundancy=pearson"],
            "compl": ["selection.qubo.redundancy=complementarity"]},
    "sel": {"single": ["selection.qubo.candidate_select=false"],
            "select": ["selection.qubo.candidate_select=true"]},
}


def run(cmd: list[str]) -> None:
    print(f"\n[job] $ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[job] done in {(time.time() - t0) / 60:.1f} min", flush=True)


def latest(name: str) -> str | None:
    hits = sorted(glob.glob(f"results/*[0-9]_{name}/summary.json"))
    return os.path.dirname(hits[-1]) if hits else None


def matrix(name: str, seeds, extra: list[str]) -> str:
    done = latest(name)
    if done:
        print(f"[job] skip {name}: {done}", flush=True)
        return done
    sets = [f"run.name={name}", f"run.seeds=[{','.join(map(str, seeds))}]"] + extra
    cmd = [sys.executable, "-m", "experiments.run_full_matrix", "--config", CONFIG]
    for s in sets:
        cmd += ["--set", s]
    run(cmd)
    return latest(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 2 budgets, cheap annealer: checks the pipeline")
    ap.add_argument("--only", choices=["main", "ablation", "post", "cross"])
    ap.add_argument("--csv-engine", default="c", choices=["c", "pyarrow"])
    ap.add_argument("--preloaded",
                    help="pickled (X, y, meta) to use instead of parsing the CSV")
    ap.add_argument("--nf-a", help="NF-ToN-IoT-v2.csv (enables the cross step)")
    ap.add_argument("--nf-b", help="NF-BoT-IoT-v2.csv")
    args = ap.parse_args()

    seeds = SEEDS[:1] if args.smoke else SEEDS
    extra = (["selection.target_k_grid=[5,15]", "selection.qubo.num_reads=60",
              "selection.qubo.num_sweeps=500", "explain.enabled=false"]
             if args.smoke else [])
    extra = [f"data.csv_engine={args.csv_engine}"] + extra
    if args.preloaded:
        extra = [f"data.preloaded={args.preloaded}"] + extra
    tag = "smoke_" if args.smoke else ""

    if args.only in (None, "cross") and args.nf_a and args.nf_b:
        if glob.glob(f"results/*[0-9]_{tag}iccit_cross/cross_aggregated.csv"):
            print("[job] skip cross: done", flush=True)
        else:
            cmd = [sys.executable, "-m", "experiments.iccit_cross",
                   "--a", args.nf_a, "--b", args.nf_b,
                   "--set", f"data.csv_engine={args.csv_engine}",
                   "--set", f"run.name={tag}iccit_cross"]
            if args.smoke:
                cmd += ["--seeds", "42", "--ks", "10", "--max-rows", "20000"]
            run(cmd)

    if args.only in (None, "main"):
        main_dir = matrix(f"{tag}iccit_main", seeds, extra)
    if args.only in (None, "ablation"):
        for rel, red, sel in itertools.product(ABLATION["rel"], ABLATION["red"],
                                               ABLATION["sel"]):
            v = f"{rel}_{red}_{sel}"
            sets = (["selection.methods=[qubo]", "explain.enabled=false"]
                    + ABLATION["rel"][rel] + ABLATION["red"][red]
                    + ABLATION["sel"][sel] + extra)
            matrix(f"{tag}ablation_{v}", seeds, sets)
    if args.only in (None, "post"):
        main_dir = latest(f"{tag}iccit_main")
        out = f"results/{tag}iccit_stats"
        os.makedirs(out, exist_ok=True)
        k = 15
        run([sys.executable, "-m", "experiments.telemetry", "--run", main_dir,
             "--k", str(k), "--csv", CSV, "--out", f"{out}/telemetry.json"])
        run([sys.executable, "-m", "experiments.stats_report",
             "--main", f"{main_dir}/metrics.csv",
             "--ablation", f"results/*[0-9]_{tag}ablation_*/metrics.csv",
             "--flagship-k", str(k), "--out", out])
    print("\n[job] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
