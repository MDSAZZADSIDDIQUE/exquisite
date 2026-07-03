@echo off
REM EXQUISITE - Windows entry point.
REM   run.bat                       -> full matrix on Edge-IIoTset (needs data/raw/edge_iiot.csv)
REM   run.bat configs\smoke.yaml    -> fast synthetic smoke run (no dataset needed)
REM   run.bat configs\edge_iiot.yaml
setlocal

if not exist .venv (
    echo [EXQUISITE] Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat

echo [EXQUISITE] Installing dependencies...
python -m pip install --upgrade pip >nul
pip install -r requirements.txt

set CONFIG=%1
if "%CONFIG%"=="" set CONFIG=configs\edge_iiot.yaml

echo [EXQUISITE] Running experiment matrix with %CONFIG%
python -m experiments.run_full_matrix --config %CONFIG%

endlocal
