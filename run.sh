#!/usr/bin/env bash
# EXQUISITE - POSIX entry point.
#   ./run.sh                     -> full matrix on Edge-IIoTset (needs data/raw/edge_iiot.csv)
#   ./run.sh configs/smoke.yaml  -> fast synthetic smoke run (no dataset needed)
set -euo pipefail

if [ ! -d ".venv" ]; then
    echo "[EXQUISITE] Creating virtual environment..."
    python -m venv .venv
fi

# Activate (Windows Git-Bash uses Scripts/, Unix uses bin/).
if [ -f ".venv/Scripts/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/Scripts/activate
else
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

echo "[EXQUISITE] Installing dependencies..."
python -m pip install --upgrade pip >/dev/null
pip install -r requirements.txt

CONFIG="${1:-configs/edge_iiot.yaml}"
echo "[EXQUISITE] Running experiment matrix with ${CONFIG}"
python -m experiments.run_full_matrix --config "${CONFIG}"
