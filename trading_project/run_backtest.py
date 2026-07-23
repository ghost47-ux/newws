#!/usr/bin/env python3
"""
run_backtest.py — Entry point for the XAU/USD Market Analysis Engine.

Usage:
  python run_backtest.py --iter BASELINE_V1
  python run_backtest.py --iter BASELINE_V1 --holdout
  python run_backtest.py --iter ITER_02 --full --hypothesis "..." --edit "..."

  --iter     Iteration label, used to name result files in trading_engine/results/
  --holdout  Run on holdout period only  (2025-07-01 → 2026-01-01)
  --insample Run on in-sample period only (2024-01-01 → 2025-06-30)
  --full     Run both periods (in-sample first, then holdout)
  (default)  In-sample only

Always run in-sample first, then --holdout to verify generalization.
Keep a change only if BOTH periods improve (or holdout improves without IS collapse).
"""

import os
import sys
import argparse

# ── Must run from workspace root so relative data paths resolve correctly ──────
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="XAU/USD Market Analysis Engine Backtest")
parser.add_argument("--iter",       required=True,       help="Iteration label (e.g. BASELINE_V1)")
parser.add_argument("--holdout",    action="store_true", help="Holdout period only (2025-07-01 → 2026-01-01)")
parser.add_argument("--insample",   action="store_true", help="In-sample period only (default)")
parser.add_argument("--full",       action="store_true", help="Both in-sample and holdout")
parser.add_argument("--hypothesis", default="",          help="Hypothesis being tested")
parser.add_argument("--edit",       default="",          help="What was changed in this iteration")
args = parser.parse_args()

# ── Imports (after chdir) ──────────────────────────────────────────────────────
from trading_engine.backtest import run_backtest, write_report, log_iteration
from trading_engine.config import (
    INSAMPLE_START, INSAMPLE_END,
    HOLDOUT_START, HOLDOUT_END,
)


def run_period(start: str, end: str, label: str, suffix: str) -> dict:
    """Run one backtest period and write its report. Returns filled-trade stats."""
    full_label = f"{label}_{suffix}"
    result     = run_backtest(start, end, label=full_label)
    write_report(result, full_label,
                 hypothesis=args.hypothesis,
                 edit_made=args.edit)

    # Return a minimal stats dict for the iteration log
    trades = [t for t in result["trades"]
              if t.get("exec_status") not in ("MISSED_OPPORTUNITY", "UNFILLED")]
    if not trades:
        return dict(n=0, win_rate="N/A", expectancy="N/A", max_drawdown="N/A")

    import numpy as np
    from trading_engine.config import BACKTEST as BT_CFG
    pnls   = [t["pnl"] for t in trades]
    wins   = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    equity = list(__import__("itertools").accumulate([BT_CFG["initial_equity"]] + pnls))
    peak   = equity[0]
    max_dd = 0.0
    for e in equity:
        if e > peak: peak = e
        max_dd = min(max_dd, e - peak)
    wr  = len(wins) / len(trades) * 100
    avg_w = sum(wins) / len(wins)     if wins   else 0.0
    avg_l = sum(losses) / len(losses) if losses else 0.0
    exp   = (wr / 100) * avg_w + (1 - wr / 100) * avg_l
    return dict(n=len(trades), win_rate=round(wr, 2),
                expectancy=round(exp, 4), max_drawdown=round(max_dd, 4))


if args.full:
    is_stats = run_period(INSAMPLE_START, INSAMPLE_END, args.iter, "IS")
    ho_stats = run_period(HOLDOUT_START,  HOLDOUT_END,  args.iter, "HO")
    log_iteration(args.iter, args.hypothesis, args.edit, is_stats, ho_stats)

elif args.holdout:
    ho_stats = run_period(HOLDOUT_START, HOLDOUT_END, args.iter, "HO")
    log_iteration(args.iter, args.hypothesis, args.edit, {}, ho_stats)

else:
    # Default / --insample: in-sample only
    is_stats = run_period(INSAMPLE_START, INSAMPLE_END, args.iter, "IS")
    log_iteration(args.iter, args.hypothesis, args.edit, is_stats)
