#!/bin/bash
# ============================================================
#  Quant-Grade Backtesting Engine — Standalone Launcher
#  Location: /Users/ovi/trading-project-lego-tools/backtester/
#  Zero Claude tokens. Run independently.
# ============================================================
#
# Usage:
#   ./run.sh --all
#   ./run.sh -s volume_profile_sweep -S EURUSD,GBPJPY -t 15m
#   ./run.sh -s dealing_range -S GBPJPY -t 15m --walk-forward
#   ./run.sh --all --validate --monte-carlo 10000
#
# First time setup:
#   cd /Users/ovi/trading-project-lego-tools/backtester
#   python3 -m venv .venv
#   source .venv/bin/activate
#   pip install -r requirements.txt
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

# Activate venv
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "ERROR: Virtual environment not found at $VENV_DIR"
    echo "Run: cd $SCRIPT_DIR && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

# Run backtester (parent dir in PYTHONPATH so 'backtester' package resolves)
export PYTHONPATH="$SCRIPT_DIR/.."
exec "$VENV_DIR/bin/python3" "$SCRIPT_DIR/backtest.py" "$@"
