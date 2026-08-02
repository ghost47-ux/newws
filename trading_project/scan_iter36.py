#!/usr/bin/env python3
"""ITER_36: full execution forensics + fix safety scans."""
import json
import pandas as pd
import numpy as np
from trading_engine.backtest import prepare_data

df, htf_series = prepare_data("2024-07-21", "2024-10-16")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_dt"] = pd.to_datetime(df["datetime"])

recs = [json.loads(l) for l in open(
    "trading_engine/results/micro_backtest_2024-09-19_to_2024-10-16.jsonl", encoding="utf-8")]

print("========== LOSS EXECUTION DETAILS ==========")
for r in recs:
    d = r.get("trade_date")
    if d not in ("2024-09-24", "2024-10-04", "2024-10-05", "2024-10-08", "2024-10-14"):
        continue
    sim = r.get("simulation", {}); plan = r.get("execution_plan", {})
    i = r.get("selected_bar")
    atr = float(df["atr"].iloc[i]) if "atr" in df.columns else 0
    det = None
    for s in r.get("full_snapshots", []):
        if s.get("bar_idx") == i:
            det = s.get("detail", {}); break
    print("===== %s %s bar=%d =====" % (d, r.get("direction"), i))
    print("  actual_entry=%s fill_delay=%s outcome=%s pnl=%.2f mfe=%.2f mae=%.2f bars=%s" % (
        sim.get("actual_entry"), sim.get("fill_delay_bars"), sim.get("outcome"),
        sim.get("pnl", 0), sim.get("mfe", 0), sim.get("mae", 0), sim.get("bars_held")))
    print("  atr=%.2f stop_dist=%.2f | timing=%s" % (atr,
          abs(r.get("entry_price", 0) - sim.get("stop_loss", 0)),
          det.get("timing") if det else None))
    print("  plan: type=%s entry=%.2f zone=[%.2f,%.2f] r=%.3f c=%.3f" % (
        plan.get("execution_type"), plan.get("entry_price"),
        plan.get("entry_zone_top"), plan.get("entry_zone_bot"),
        plan.get("retracement_prob"), plan.get("continuation_prob")))
    print("  reasoning: %s" % str(plan.get("reasoning"))[:500])
    if det:
        print("  timing=%s disp=%.2f price_pos20=%.2f price_pos50=%.2f bb_width=%.2f lr_slope_z=%.2f" % (
            det.get("timing"), det.get("disp_pct", 0), det.get("price_pos_20", 0),
            det.get("price_pos_50", 0), det.get("bb_width_pct", 0), det.get("lr_slope_z", 0)))

print("")
print("========== FIX SAFETY SCANS ==========")

# Scan 1: cond 1/11 usage across BOTH micro sets (extreme expansion flip)
print("--- Scan A: extreme-expansion exhaustion (cond 1 LONG / cond 11 SHORT) in both sets ---")
for fn in ["trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl",
           "trading_engine/results/micro_backtest_2024-09-19_to_2024-10-16.jsonl"]:
    for r in [json.loads(l) for l in open(fn, encoding="utf-8")]:
        det = None
        for s in r.get("full_snapshots", []):
            if s.get("bar_idx") == r.get("selected_bar"):
                det = s.get("detail", {}); break
        exp_k = "expansion_long" if r.get("direction") == "LONG" else "expansion_short"
        exp = float(det.get(exp_k, 0)) if det else 0
        if exp > 0.90:
            print("  %s %s bar=%s exp_%s=%.2f outcome=%s pnl=%.2f htf=%.3f struct=%s sweep=%s" % (
                r["trade_date"], r.get("direction"), r.get("selected_bar"),
                "l" if r.get("direction") == "LONG" else "s", exp,
                r.get("simulation", {}).get("outcome"), r.get("simulation", {}).get("pnl", 0),
                r.get("scorer_htf", 0), det.get("struct_label"), det.get("sweep_type")))

# Scan 2: SSL sweep SHORT trades (candidate for cond 36 extension)
print("--- Scan B: SHORT trades with SSL sweeps in both sets ---")
for fn in ["trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl",
           "trading_engine/results/micro_backtest_2024-09-19_to_2024-10-16.jsonl"]:
    for r in [json.loads(l) for l in open(fn, encoding="utf-8")]:
        det = None
        for s in r.get("full_snapshots", []):
            if s.get("bar_idx") == r.get("selected_bar"):
                det = s.get("detail", {}); break
        sw = str(det.get("sweep_type", "")) if det else ""
        if r.get("direction") == "SHORT" and "SSL" in sw:
            sim = r.get("simulation", {}); cfs = r.get("counterfactual_simulation", {})
            print("  %s SHORT bar=%s sweep=%s reclaim=%s rej_l=%.2f rej_s=%.2f liq_l=%.2f liq_s=%.2f htf=%.3f struct=%s | out=%s pnl=%.2f cf_pnl=%.2f" % (
                r["trade_date"], r.get("selected_bar"), sw, det.get("sweep_reclaim"),
                det.get("rejection_long", 0), det.get("rejection_short", 0),
                det.get("liquidity_long", 0), det.get("liquidity_short", 0),
                r.get("scorer_htf", 0), det.get("struct_label"),
                sim.get("outcome"), sim.get("pnl", 0), cfs.get("pnl", 0)))

# Scan 3: sweep_reclaim trades and their exec types (ITER_34 force-MARKET risk)
print("--- Scan C: sweep_reclaim trades + exec type (force-MARKET risk) ---")
for fn in ["trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl",
           "trading_engine/results/micro_backtest_2024-09-19_to_2024-10-16.jsonl"]:
    for r in [json.loads(l) for l in open(fn, encoding="utf-8")]:
        det = None
        for s in r.get("full_snapshots", []):
            if s.get("bar_idx") == r.get("selected_bar"):
                det = s.get("detail", {}); break
        if det and det.get("sweep_reclaim"):
            sim = r.get("simulation", {})
            print("  %s %s bar=%s sweep=%s exec=%s out=%s pnl=%.2f rej_dir=%.2f acc_dir=%.2f" % (
                r["trade_date"], r.get("direction"), r.get("selected_bar"),
                det.get("sweep_type"), sim.get("exec_type"), sim.get("outcome"),
                sim.get("pnl", 0),
                det.get("rejection_long" if r.get("direction") == "LONG" else "rejection_short", 0),
                det.get("acceptance_long" if r.get("direction") == "LONG" else "acceptance_short", 0)))
