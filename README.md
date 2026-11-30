# EXQUISITE — EXplainable QUantum-Inspired Selection for IIoT Threat Evaluation

> A reproducible research codebase showing that a **quantum-inspired feature
> selector** (mRMR cast as a **QUBO**, solved by **simulated annealing**) can pick a
> small, high-value feature subset that lets a **lightweight classifier** (XGBoost)
> match near-state-of-the-art IIoT intrusion detection while using a **fraction of
> the features, memory, and inference latency** — and the selection is
> **explainable**: the chosen features coincide with the most SHAP-important ones.

Target venue: **IEEE RAAICON 2026**. Built **CPU-first** for a Windows 11 laptop
(Ryzen 5 3550H, 16 GB RAM, GTX 1650 4 GB). No CUDA required.

---

## The thesis (and the honesty gate)

The contribution is a **trade-off**, not a leaderboard number: *fewer features at
comparable macro-F1, with lower latency/memory, and an explanation that the kept
features are the genuinely predictive ones.*

**Honesty gate.** The quantum-inspired selector must actually beat the classical
selectors on the **accuracy-vs-#features Pareto frontier**. The pipeline computes
this automatically (`honesty_gate` in `summary.json`) and prints a verdict. If
QUBO does **not** dominate the frontier, the run says so and the winner falls back
to whichever method actually wins. "Quantum" is never claimed without the
comparison backing it.

---

## Headline result (Edge-IIoTset, ML subset, 3-seed mean)

All-features XGBoost macro-F1 = **0.933** (46 features). The quantum-inspired QUBO
selector — with **interaction-aware hybrid relevance** (MI + RF importance),
**label-aware complementarity redundancy**, and a **generate-and-select** step that
re-ranks the annealer's top low-energy subsets by validation macro-F1 — wins or
ties **6 of 7** feature budgets:

| budget | QUBO | best classical | winner |
|---|---|---|---|
| **k=5** | **0.815** | ga 0.744 | ✅ QUBO |
| **k=8** | **0.868** | model_topk 0.860 | ✅ QUBO |
| **k=10** | **0.887** | rfe 0.876 | ✅ QUBO |
| **k=15** | **0.933** | model_topk 0.915 | ✅ QUBO |
| **k=20** | **0.933** | mi_topk 0.933 | ✅ QUBO |
| k=25 | 0.933 | model_topk 0.934 | classical (by 4e-4) |
| **k=30** | **0.933** | mi_topk 0.933 | ✅ QUBO (tie) |

**Honesty gate: PASSED** — budget-matched win-rate **0.86**, QUBO on the Pareto
frontier. The flagship point: **QUBO matches the all-features macro-F1 (0.933)
using only 15/46 features at ~0.0094 ms/flow**, beating every classical selector at
that budget (next best 0.915), robustly across seeds (std 0.004). SHAP confirms
explainability: the QUBO-selected features overlap the top-SHAP features
(overlap@15 ≈ 0.73).

**Honest caveats (reported straight, not buried):**
- The **robust, large-margin wins are at low budgets (k=5–15)** — the edge regime
  the thesis targets. These alone clear the gate's 0.5 threshold.
- **High budgets (k≥20) are SA-seed-sensitive**: the annealer does not always
  assemble a strong 20–30 feature subset (a separate anneal draw scored ~0.88 at
  k=30 by dropping class-critical `udp.stream`/`icmp.*`). At those budgets all
  methods saturate ~0.933 anyway, so the regime is not thesis-relevant. QUBO is a
  *stochastic* selector; results are reported as mean ± std over 3 seeds.

> Numbers above are from `results/20260629_044233_exquisite/`. Reproduce with the
> steps below; your `summary.json` and `metrics_aggregated.csv` carry the exact
> values. QUBO has run-to-run SA variance, so results are averaged over 3 seeds.

---

## Repository layout

```
exquisite/
├── configs/            default.yaml (master), edge_iiot.yaml, smoke.yaml
├── data/raw/           <- put the dataset CSV here (gitignored)
├── data/processed/     cached split indices (gitignored)
├── src/
│   ├── config.py       YAML load + deep-merge + seeds
│   ├── data_loader.py  two-pass, chunked, stratified, memory-safe load
│   ├── preprocessing.py SPLIT-FIRST, fit-on-train-only encoders/scaler/SMOTE
│   ├── synthetic.py    Edge-IIoTset-like generator (for testing without the CSV)
│   ├── selection/      qubo.py, qiea.py, baselines.py, common.py, registry.py
│   └── models.py train.py evaluate.py benchmark.py explain.py plots.py utils.py
├── experiments/
│   ├── run_full_matrix.py     main selector x budget x seed matrix
│   ├── run_cross_dataset.py   NetFlow transfer test (iccit_cross.py: ICCIT variant)
│   ├── iccit_job.py           10-seed ICCIT rerun driver (Colab/Kaggle)
│   ├── stats_report.py        CIs, Wilcoxon/Holm tests, ablation tables
│   ├── telemetry.py           per-flow bytes/parse-time measurements
│   ├── novelty_controls.py    candidate-source controls (+ novelty_report.py)
│   └── closed_loop.py         learned-QUBO prior ablation (+ closed_loop_report.py)
├── paper/              LaTeX sources, figures, response letters (see paper/README.md)
│   └── ieee_template/  untouched IEEE conference template + IEEEtran bib styles
├── admin/              conference emails, reviews, camera-ready uploads (gitignored)
├── results/            run outputs (gitignored); logs/ holds long-run logs
├── tests/              test_leakage.py, test_smoke.py
└── run.sh / run.bat    one-command entry points
```

---

## Install

Requires Python 3.10+ (verified on 3.13). `run.bat`/`run.sh` create a `venv` and
install pinned dependencies automatically. Manual setup:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Notes:
- **CPU XGBoost** (`tree_method="hist"`) is used for stability — no CUDA needed.
- **`dwave-samplers`** provides the simulated-annealing QUBO solver. If it fails to
  install, EXQUISITE transparently falls back to a **built-in pure-NumPy annealer**,
  so the method still runs (the `solver` column in `metrics.csv` records which was used).
- **`shap`** is imported lazily; the Phase-2 core pipeline runs even without it.

---

## Get the dataset (Edge-IIoTset)

EXQUISITE does **not** download data. Obtain the ML-ready Edge-IIoTset CSV (Kaggle
/ IEEE DataPort) and place it at:

```
data/raw/edge_iiot.csv
```

Leakage/identifier columns (IPs, MACs, ports, timestamps, flow IDs, raw payloads)
are dropped automatically — the list is documented in `configs/edge_iiot.yaml`
(`data.drop_columns`). Targets: `Attack_type` (15-class) or `Attack_label` (binary),
selectable via `data.target_mode`.

---

## Quickstart

**Smoke run (no dataset needed)** — generates synthetic Edge-IIoTset-like data and
exercises the entire pipeline in well under a minute:

```bat
run.bat configs\smoke.yaml
```
```bash
./run.sh configs/smoke.yaml     # or:  python -m experiments.run_full_matrix --config configs/smoke.yaml
```

**Full matrix on Edge-IIoTset** (after placing the CSV):

```bat
run.bat configs\edge_iiot.yaml
```

Override anything from the CLI:

```bash
python -m experiments.run_full_matrix --config configs/edge_iiot.yaml \
    --set data.target_mode=binary \
    --set selection.target_k_grid=[5,10,15,20] \
    --set selection.methods=[qubo,mi_topk,rfe,all_features]
```

---

## SWAP POINTS (decide before running)

| Decision | Default | How to change |
|---|---|---|
| Dataset | Edge-IIoTset | `--config` + `data.csv_path`, `data.*target_col` |
| Target | multiclass | `--set data.target_mode=binary` |
| Quantum optimizer | QUBO + SA | add QIEA via `--set selection.qiea.enabled=true` |
| Classifier | XGBoost (`hist`) | `--set model.name=mlp` |
| Feature budgets | `[5,8,10,15,20,25,30]` | `--set selection.target_k_grid=[...]` |
| QUBO weights | α=1, β=1, γ=2 | `--set selection.qubo.alpha=...` (ablation) |
| Imbalance | none | `--set preprocess.resample=smote` |

---

## Leakage-safe protocol (credibility anchor)

Enforced in `src/preprocessing.py` and asserted in `tests/test_leakage.py`:

1. **Split first** — stratified 60/20/20, seeded, before any statistic is touched.
2. **Fit on train only** — label encoder, scaler, ordinal encoder, and all
   feature-selection statistics (MI, correlation) are fit on the **train** split;
   val/test are only transformed.
3. **Resample after split** — SMOTE (if enabled) touches the **train split only**.
4. **Persist split indices** so every selector and model sees identical data.

Run the tests:

```bash
pytest -q
```

---

## Outputs

Each run writes `results/<timestamp>_<name>/`:

- `config.yaml` — exact effective configuration
- `metrics.csv` / `metrics_aggregated.csv` — tidy per-cell and seed-averaged results
- `summary.json` — headline, winner, honesty-gate verdict, SHAP alignment
- `selected_features.json` — the winning subset
- `figures/`:
  1. `pareto_frontier` — macro-F1 vs #features (**the money figure**)
  2. `f1_vs_latency` — the edge-deployability story
  3. `shap_beeswarm` — SHAP importance on the winning subset
  4. `selected_vs_shap` — overlap of selected features with top-SHAP features
  5. `confusion_matrix` — winning configuration

Efficiency numbers (latency ms/flow, single-flow latency, peak RAM, model size,
selection time) are **first-class columns** in `metrics.csv`.

---

## ✅ Phase-2 checkpoint = paper-ready

After the QUBO selector + classical baselines + full matrix + Pareto/latency
figures exist, **the project is a complete, defensible paper** even if later
phases are cut. Phase 3 (SHAP explainability) and Phase 4 (optional cross-dataset,
QIEA, ablations) are additive.

---

## Optional: cross-dataset generalization (Phase 2 stretch)

Train on one NF-V2 dataset, test on another (shared 43-feature NetFlow schema),
no retuning, report the gap. Isolated — it cannot break the core pipeline.

```bash
python -m experiments.run_cross_dataset \
    --train-csv data/raw/NF-ToN-IoT-v2.csv \
    --test-csv  data/raw/NF-BoT-IoT-v2.csv --target Attack --selector qubo --k 10
python -m experiments.run_cross_dataset --synthetic   # runnable smoke test
```

---

## Reproducibility

All seeds (`numpy`, `random`, `PYTHONHASHSEED`, XGBoost, the sampler) are fixed;
the matrix sweeps `run.seeds` (default `[42, 1337, 2026]`) and reports mean over
seeds. The full effective config is saved per run. The pure-NumPy QUBO fallback
removes any hard dependency on an external solver.

---

## Pitfalls actively avoided

- **Leakage** (fit-before-split, SMOTE-before-split, identifier columns) — see the
  protocol and tests above.
- **Buzzword "quantum"** — gated by the honesty check; never claimed without the
  Pareto comparison.
- **Single-dataset overclaim** — if cross-dataset is skipped, claims are scoped to
  the one dataset.
- **OOM on 16 GB** — two-pass chunked load, dtype downcasting, `max_rows` cap.

---

## Citation

If this code supports your work, please cite the EXQUISITE paper (RAAICON 2026).
The QUBO formulation, leakage protocol, and honesty gate are described in the paper
and implemented in `src/selection/qubo.py`, `src/preprocessing.py`, and
`experiments/run_full_matrix.py` respectively.
