#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install -r requirements.txt
fi

echo "Starting TablePulse Pro on http://localhost:8020 ..."
exec .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8020 --reload
