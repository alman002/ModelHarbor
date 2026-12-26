#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MLFLOW_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ -n "${MODELHARBOR_PYTHON:-}" ]]; then PY="$MODELHARBOR_PYTHON"
elif command -v python3.12 >/dev/null; then PY=python3.12
else PY=python3; fi
if [[ ! -x .venv/bin/python ]]; then "$PY" -m venv .venv; fi
if [[ ! -e .venv/.modelharbor-ready ]] || ! cmp -s requirements.txt .venv/.modelharbor-ready; then
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/.modelharbor-ready
fi
exec .venv/bin/python -m uvicorn modelharbor.api:app --host 127.0.0.1 --port "${PORT:-8788}"
