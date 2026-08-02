#!/usr/bin/env python3
"""
micro_backtest.py — lightweight, verbose backtester for forensic trade logging.

Runs a short backtest (default 20 trades) and logs the full decision pipeline
for each taken trade: per-bar scorer snapshots, execution plan reasoning,
simulation result, and a counterfactual simulation if the bot had taken the
opposite direction. Outputs JSONL (one JSON object per trade) and a CSV summary.

Usage:
  python micro_backtest.py --start 2024-01-01 --end 2025-06-30 --limit 20

This script re-uses the project's `prepare_data`, `select_daily_trade`,
`DynamicOpportunityScorer`, `ExecutionPlanner`, and `ExecutionBacktester` so
outputs reflect the same logic as the full backtest but with verbose logs.
"""

import argparse
import json
import os
from pathlib import Path
from datetime import date

import pandas as pd

# Match the full backtest runtime: run from trading_project/ so relative data paths resolve.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from trading_engine.backtest import prepare_data
from trading_engine.opportunity import select_daily_trade
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.execution import ExecutionPlanner, ExecutionBacktester


RESULTS_DIR = Path(__file__).parent / "trading_engine" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_micro_backtest(start: str, end: str, limit: int = 20, top_n_candidates: int = 5,
                       lookback_days: int = 60):
    # ITER_35: Warmup lookback. The full backtest loads from INSAMPLE_START
    # (2024-01-01) so the regime/perception layers always have real history
    # before the first traded day. The micro harness previously loaded data
    # STARTING at the window start — the first day (08-26) had ZERO lookback,
    # every bar was INSUFFICIENT_HISTORY/WARMUP with neutral 0.5 features,
    # and the degenerate perfect score produced LONG MARKET -33.92. Load from
    # (start - lookback_days) and trade only days >= start, mirroring the
    # full backtest.
    load_start = (pd.Timestamp(start) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    df, htf_slope_series = prepare_data(load_start, end)

    if "datetime" not in df.columns:
        df = df.reset_index()
    df["_date"] = pd.to_datetime(df["datetime"]).dt.date
    start_date = pd.Timestamp(start).date()
    days = sorted(d for d in df["_date"].unique() if d >= start_date)

    planner = ExecutionPlanner()
    backtester = ExecutionBacktester()

    out_jsonl = RESULTS_DIR / f"micro_backtest_{start}_to_{end}.jsonl"
    summary_rows = []
    taken = 0

    with out_jsonl.open("w") as fh:
        for day in days:
            if taken >= limit:
                break
            mask = df["_date"] == day
            day_idxs = df.index[mask].tolist()
            if not day_idxs:
                continue

            # session filter similar to full backtest
            from trading_engine.backtest import DCFG, OPTY
            close_utc = DCFG["session_close_utc"]
            open_utc = OPTY.get("session_open_utc", 6)
            session_idxs = [i for i in day_idxs if open_utc <= pd.to_datetime(df["datetime"].iloc[i]).hour < close_utc]
            if not session_idxs:
                session_idxs = day_idxs

            # Build lightweight day_records (used by select_daily_trade)
            day_records = []
            for i in session_idxs:
                day_records.append(dict(
                    bar_idx=i,
                    bar_time=df["datetime"].iloc[i],
                    main_regime=str(df["main_regime"].iloc[i]),
                    sub_classifier=str(df["sub_classifier"].iloc[i]),
                    regime_score=float(df["regime_score"].iloc[i]) if "regime_score" in df.columns else 0.0,
                    session_label=str(df.get("session_label", pd.Series("default")).iloc[i]) if "session_label" in df.columns else "default",
                ))

            if not day_records:
                continue

            # Build scorer with session-level dominant sub_classifier/main_regime
            sub_clfs = [r.get("sub_classifier", "BALANCED_ROTATION") for r in day_records]
            main_regs = [r.get("main_regime", "RANGING") for r in day_records]
            sub_clf = pd.Series(sub_clfs).mode().iloc[0] if sub_clfs else "BALANCED_ROTATION"
            main_reg = pd.Series(main_regs).mode().iloc[0] if main_regs else "RANGING"

            day_htf = float(htf_slope_series.iloc[session_idxs].median()) if len(session_idxs) > 0 else 0.5

            scorer = DynamicOpportunityScorer(df, sub_classifier=sub_clf, htf_slope_pct=day_htf, main_regime=main_reg)

            # Capture per-bar scoring snapshots
            snapshots = []
            for k, r in enumerate(day_records):
                scorer.update(r["bar_idx"])
                # get the latest candidate (score, direction, idx, detail)
                score, direction, idx, detail = scorer._candidates[-1]
                snapshots.append(dict(bar_idx=idx, score=score, direction=direction,
                                      score_long=detail.get("momentum_long", None),
                                      score_short=detail.get("momentum_short", None),
                                      detail={k: v for k, v in detail.items()}))

            # Use existing selector for final trade (keeps parity)
            trade = select_daily_trade(day_records=day_records, df=df, htf_slope_pct=day_htf)
            if trade is None:
                continue

            # Execution planning
            plan = planner.plan(trade, df)
            plan_d = plan.to_dict() if hasattr(plan, "to_dict") else getattr(plan, "__dict__", dict())

            # Simulate
            sim = backtester.simulate(trade, plan, df)

            # Counterfactual: opposite direction
            cf_trade = trade.copy()
            cf_trade["direction"] = "SHORT" if trade["direction"] == "LONG" else "LONG"
            cf_plan = planner.plan(cf_trade, df)
            cf_sim = backtester.simulate(cf_trade, cf_plan, df)

            record = dict(
                trade_date=str(day),
                selected_bar=trade.get("bar_idx"),
                direction=trade.get("direction"),
                entry_price=trade.get("entry_price"),
                stop_loss=trade.get("stop_loss"),
                take_profit=trade.get("take_profit"),
                composite=trade.get("composite"),
                setup_tier=trade.get("setup_tier"),
                sub_classifier=trade.get("sub_classifier"),
                scorer_htf=trade.get("htf_slope"),
                scorer_snapshot_top = [dict(score=s[0], direction=s[1], bar_idx=s[2], detail=s[3]) for s in scorer.get_top_candidates(top_n_candidates)],
                full_snapshots = snapshots,
                execution_plan = plan_d,
                simulation = sim,
                counterfactual_plan = cf_plan.to_dict() if hasattr(cf_plan, "to_dict") else {},
                counterfactual_simulation = cf_sim,
            )

            fh.write(json.dumps(record, default=str) + "\n")

            summary_rows.append({
                "trade_date": str(day),
                "direction": trade.get("direction"),
                "exec_type": sim.get("exec_type"),
                "outcome": sim.get("outcome"),
                "pnl": sim.get("pnl"),
                "counterfactual_pnl": cf_sim.get("pnl"),
            })

            taken += 1

    # Write CSV summary
    df_sum = pd.DataFrame(summary_rows)
    csv_out = RESULTS_DIR / f"micro_backtest_summary_{start}_to_{end}.csv"
    df_sum.to_csv(csv_out, index=False)
    print(f"Wrote verbose micro backtest logs to: {out_jsonl}\nSummary CSV: {csv_out}")


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--top", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_micro_backtest(args.start, args.end, limit=args.limit, top_n_candidates=args.top)
