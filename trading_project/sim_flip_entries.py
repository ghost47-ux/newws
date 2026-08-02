"""Empirically simulate same-bar vs far flip entries using real SL/TP + backtester."""
import pandas as pd
import numpy as np
from trading_engine.backtest import prepare_data, DCFG, OPTY
from trading_engine.opportunity import _infer_zone, _compute_sl_tp
from trading_engine.execution import ExecutionPlanner, ExecutionBacktester
from trading_engine import utils as U

df, htf_series = prepare_data("2024-08-26", "2024-09-18")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_date"] = pd.to_datetime(df["datetime"]).dt.date
days = sorted(df["_date"].unique())
close_utc = DCFG["session_close_utc"]
open_utc = OPTY.get("session_open_utc", 6)

planner = ExecutionPlanner()
backtester = ExecutionBacktester()

# (day, bar, direction, label)
CASES = [
    ("2024-09-02", 474, "LONG", "same-bar synth LONG at 474"),
    ("2024-09-02", 499, "LONG", "far flip LONG at 499 (ACTUAL)"),
    ("2024-09-04", 642, "SHORT", "same-bar synth SHORT at 642"),
    ("2024-09-04", 668, "SHORT", "far flip SHORT at 668 (ACTUAL)"),
    ("2024-09-11", 1105, "LONG", "same-bar synth LONG at 1105"),
    ("2024-09-11", 1127, "LONG", "far flip LONG at 1127 (ACTUAL)"),
]

def build_trade(day, bar_idx, direction, sub_clf, main_reg, htf):
    i = bar_idx
    entry = float(df["close"].iloc[i])
    atr = U.safe_get(df, "atr", i, 1.0)
    if atr <= 0:
        atr = 1.0
    zone = _infer_zone(df, i, direction, atr)
    sl, tp, used_tp = _compute_sl_tp(df, i, direction, entry, zone, atr,
                                     sub_clf=sub_clf, htf_slope_pct=htf, main_regime=main_reg)
    return dict(
        bar_idx=i, direction=direction, entry_price=entry, stop_loss=sl, take_profit=tp,
        sub_classifier=sub_clf, main_regime=main_reg, htf_slope=htf,
        rejection_long=0.5, rejection_short=0.5, acceptance_long=0.5, acceptance_short=0.5,
        momentum_label="", expansion_label="", struct_label="",
        position_size=1.0, composite=60.0, abs_composite=60.0, opportunity_score=0.6,
        setup_tier="B", setup_scenario="SCORED", forced_low_confidence=False,
        degenerate_forced=False, used_structural_tp=False, setup_state="SCORED",
        setup_quality=4, zone_type="NONE", sweep_type="NONE", sweep_reclaim=False,
        session_label="ny_main", regime_score=0.6, exhaustion_long=0.3, exhaustion_short=0.3,
        expansion_long=0.3, expansion_short=0.3, long_penalty=1.0, short_penalty=1.0,
        narrative_mult=1.0, scorer_sub_clf=sub_clf,
        exhaustion_flipped=False, exhaustion_detected=False,
    )

for day_str, bar, direction, label in CASES:
    mask = df["_date"] == pd.Timestamp(day_str).date()
    day_idxs = df.index[mask].tolist()
    session_idxs = [i for i in day_idxs if open_utc <= pd.to_datetime(df["datetime"].iloc[i]).hour < close_utc]
    if not session_idxs:
        session_idxs = day_idxs
    sub_clfs = [str(df["sub_classifier"].iloc[i]) for i in session_idxs]
    main_regs = [str(df["main_regime"].iloc[i]) for i in session_idxs]
    sub_clf = pd.Series(sub_clfs).mode().iloc[0]
    main_reg = pd.Series(main_regs).mode().iloc[0]
    day_htf = float(htf_series.iloc[session_idxs].median())

    trade = build_trade(day_str, bar, direction, sub_clf, main_reg, day_htf)
    plan = planner.plan(trade, df)
    sim = backtester.simulate(trade, plan, df)
    print("%-40s | bar=%-4d dir=%-5s entry=%7.2f sl=%7.2f tp=%7.2f | exec=%-6s out=%-10s pnl=%+8.2f mfe=%+7.2f mae=%+7.2f" % (
        label, bar, direction, trade["entry_price"], trade["stop_loss"], trade["take_profit"],
        plan.execution_type, sim.get("outcome"), sim.get("pnl", 0), sim.get("mfe", 0), sim.get("mae", 0)))
