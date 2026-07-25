"""Forensic same-day candidate audit for the micro-backtest window.

This tool evaluates the selected daily trade alongside the highest-ranked valid
alternatives using the production scorer, planner and simulator.  It is an
analysis aid only: all decisions still originate from the main engine.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from collections import Counter

import pandas as pd

from trading_engine.backtest import prepare_data
from trading_engine.opportunity import (
    _compute_sl_tp,
    _infer_zone,
    _score_to_size_tier,
    select_daily_trade,
)
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.execution import ExecutionBacktester, ExecutionPlanner
from trading_engine import utils as U


def _candidate_trade(base: dict, df: pd.DataFrame, htf: float, main_regime: str,
                     sub_classifier: str, score: float, direction: str, i: int,
                     detail: dict) -> dict:
    trade = deepcopy(base)
    entry = float(df["close"].iloc[i])
    atr = U.safe_get(df, "atr", i, 1.0) or 1.0
    zone = _infer_zone(df, i, direction, atr)
    sl, tp, structural_tp = _compute_sl_tp(df, i, direction, entry, zone, atr)
    size, tier = _score_to_size_tier(score)

    trade.update(
        bar_idx=i, bar_time=df["datetime"].iloc[i], direction=direction,
        entry_price=entry, stop_loss=sl, take_profit=tp,
        position_size=size, setup_tier=tier, composite=score * 100.0,
        abs_composite=score * 100.0, opportunity_score=score,
        setup_quality=int(round(score * 6)), used_structural_tp=structural_tp,
        main_regime=main_regime, sub_classifier=sub_classifier,
        htf_slope=htf, sweep_type=detail.get("sweep_type", "NONE"),
        sweep_reclaim=detail.get("sweep_reclaim", False),
        struct_label=detail.get("struct_label", ""),
        rejection_label=detail.get("rejection_label", ""),
        acceptance_long=detail.get("acceptance_long", 0.0),
        rejection_long=detail.get("rejection_long", 0.0),
        rejection_short=detail.get("rejection_short", 0.0),
        structure_score=detail.get(f"structure_{direction.lower()}", 0.0) * 100,
        character_score=detail.get(f"momentum_{direction.lower()}", 0.0) * 100,
        location_score=detail.get(f"imbalance_{direction.lower()}", 0.0) * 100,
        liquidity_score=detail.get(f"liquidity_{direction.lower()}", 0.0) * 100,
        exhaustion_score=detail.get(f"exhaustion_{direction.lower()}", 0.0) * 100,
    )
    return trade


def run(start: str, end: str, top: int) -> None:
    df, htf_series = prepare_data(start, end)
    df["_date"] = pd.to_datetime(df["datetime"]).dt.date
    planner, simulator = ExecutionPlanner(), ExecutionBacktester()

    for day in sorted(df["_date"].unique()):
        indices = df.index[df["_date"] == day].tolist()
        records = [dict(
            bar_idx=i, bar_time=df["datetime"].iloc[i],
            main_regime=str(df["main_regime"].iloc[i]),
            sub_classifier=str(df["sub_classifier"].iloc[i]),
            session_label=str(df.get("session_label", pd.Series("default")).iloc[i]),
        ) for i in indices]
        if not records:
            continue
        base = select_daily_trade(records, df, float(htf_series.iloc[indices].median()))
        if base is None:
            continue
        base_plan = planner.plan(base, df)
        base_result = simulator.simulate(base, base_plan, df)
        if base_result["outcome"] != "SL":
            continue

        sub = Counter(r["sub_classifier"] for r in records).most_common(1)[0][0]
        regime = Counter(r["main_regime"] for r in records).most_common(1)[0][0]
        htf = float(htf_series.iloc[indices].median())
        scorer = DynamicOpportunityScorer(df, sub, htf, regime)
        for record in records:
            scorer.update(record["bar_idx"])

        print(f"\n{day} selected={base['direction']} {base_plan.execution_type} SL")
        for score, direction, i, detail in scorer.get_top_candidates(top):
            candidate = _candidate_trade(base, df, htf, regime, sub, score, direction, i, detail)
            plan = planner.plan(candidate, df)
            result = simulator.simulate(candidate, plan, df)
            print(
                f"  {direction:<5} bar={i:<5} score={score:.3f} "
                f"{plan.execution_type:<6} {result['outcome']:<16} "
                f"mfe={result['mfe']:.2f} "
                f"{detail.get('struct_label','')} | {detail.get('acceptance_label','')}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    run(args.start, args.end, args.top)
