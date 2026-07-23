#!/bin/bash
# Run ITER_07 backtest via nix-shell with Python + scientific packages
set -e
cd "$(dirname "$0")"

echo "=== ITER_07_STOP_SWEEP_ROOM ==="
echo "Running IN-SAMPLE (2024-01-01 → 2025-06-30) ..."
nix-shell -p "python313.withPackages(ps: [ps.numpy ps.pandas ps.scipy])" \
  --run "python3 run_backtest.py \
    --iter ITER_07_STOP_SWEEP_ROOM \
    --insample \
    --hypothesis 'STOP false breakout fix: crush STOP score on sweep+reclaim bars (×0.40 penalty); add room-to-opposing-swing factor to STOP scorer to avoid breakouts into nearby resistance.' \
    --edit 'execution.py _score_stop(): added room_score (opposing swing runway), rebalanced weights, sweep+reclaim × 0.40 penalty before Tier-B adjustment'" 2>&1

echo ""
echo "Running HOLD-OUT (2025-07-01 → 2026-01-01) ..."
nix-shell -p "python313.withPackages(ps: [ps.numpy ps.pandas ps.scipy])" \
  --run "python3 run_backtest.py \
    --iter ITER_07_STOP_SWEEP_ROOM \
    --holdout \
    --hypothesis 'STOP false breakout fix: crush STOP score on sweep+reclaim bars (×0.40 penalty); add room-to-opposing-swing factor to STOP scorer to avoid breakouts into nearby resistance.' \
    --edit 'execution.py _score_stop(): added room_score (opposing swing runway), rebalanced weights, sweep+reclaim × 0.40 penalty before Tier-B adjustment'" 2>&1

echo ""
echo "=== DONE ==="
