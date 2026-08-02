#!/usr/bin/env python3
"""ITER_36 calibration: stop/TP geometry + truncated-session timing across both micro sets."""
import json
import pandas as pd
from trading_engine.backtest import prepare_data

df, htf_series = prepare_data("2024-07-21", "2024-10-16")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_dt"] = pd.to_datetime(df["datetime"])
df["_date"] = df["_dt"].dt.date

print("=== ALL TRADES: stop/TP geometry (both sets) ===")
print("%-10s %-6s %-4s %-18s %-18s %6s %6s %6s | %-12s %7s %6s" % (
    "date", "dir", "bar", "sub", "main_reg", "stopA", "tpA", "timing", "outcome", "pnl", "mfeA"))
for fn in ["trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl",
           "trading_engine/results/micro_backtest_2024-09-19_to_2024-10-16.jsonl"]:
    for r in [json.loads(l) for l in open(fn, encoding="utf-8")]:
        sim = r.get("simulation", {})
        i = r.get("selected_bar")
        atr = float(df["atr"].iloc[i]) if "atr" in df.columns else 1.0
        det = None
        for s in r.get("full_snapshots", []):
            if s.get("bar_idx") == i:
                det = s.get("detail", {}); break
        entry = r.get("entry_price", 0)
        sl = sim.get("stop_loss", 0); tp = sim.get("take_profit", 0)
        stop_a = abs(entry - sl) / atr if atr else 0
        tp_a = abs(tp - entry) / atr if atr else 0
        mfe_a = sim.get("mfe", 0) / atr if atr else 0
        print("%-10s %-6s %-4d %-18s %-18s %6.2f %6.2f %6.2f | %-12s %7.2f %6.2f" % (
            r["trade_date"], r.get("direction"), i, r.get("sub_classifier"),
            r.get("main_regime", "?"), stop_a, tp_a,
            (det.get("timing", 0) if det else 0),
            sim.get("outcome"), sim.get("pnl", 0), mfe_a))

print("")
print("=== Truncated sessions: timing/rejection/outcome ===")
for day_str in ["2024-08-31", "2024-09-07", "2024-09-14", "2024-10-05", "2024-09-21"]:
    for fn in ["trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl",
               "trading_engine/results/micro_backtest_2024-09-19_to_2024-10-16.jsonl"]:
        for r in [json.loads(l) for l in open(fn, encoding="utf-8")]:
            if r["trade_date"] == day_str:
                i = r.get("selected_bar")
                det = None
                for s in r.get("full_snapshots", []):
                    if s.get("bar_idx") == i:
                        det = s.get("detail", {}); break
                sim = r.get("simulation", {})
                print("  %s %s bar=%d timing=%s rej_l=%.2f rej_s=%.2f out=%s pnl=%.2f" % (
                    day_str, r.get("direction"), i,
                    (det.get("timing") if det else "?"),
                    (det.get("rejection_long", 0) if det else 0),
                    (det.get("rejection_short", 0) if det else 0),
                    sim.get("outcome"), sim.get("pnl", 0)))
