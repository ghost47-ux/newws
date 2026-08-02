#!/usr/bin/env python3
"""Dump actual 15M price action around each trade's selected bar to reconstruct
what the market actually did (direction confirmation + entry timing analysis)."""
import json, sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, ".")
from trading_engine.backtest import prepare_data

START, END = "2024-08-26", "2024-09-18"
df, htf_series = prepare_data(START, END)
if "datetime" not in df.columns:
    df = df.reset_index()
df["_date"] = pd.to_datetime(df["datetime"]).dt.date

records = [json.loads(l) for l in open("trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl", encoding="utf-8")]

for t in records:
    i = t["selected_bar"]
    direction = t["direction"]
    sim = t["simulation"]
    plan = t["execution_plan"]
    print(f"\n=== {t['trade_date']} | {direction} | bar={i} | exec={sim.get('exec_type')} | out={sim.get('outcome')} | pnl={sim.get('pnl'):.2f}")
    print(f"  entry={t['entry_price']:.2f} sl={t['stop_loss']:.2f} tp={t['take_profit']:.2f}")
    # Print 12 bars before and 24 bars after (or until SL/TP hit)
    print(f"  {'bar':>4} {'time':>17} {'high':>9} {'low':>9} {'close':>9} {'mfe':>7} {'mae':>7} | regime/sub")
    entry_ts = df["datetime"].iloc[i]
    n_after = min(24, len(df) - i - 1)
    for k in range(max(0, i - 4), i + n_after + 1):
        row = df.iloc[k]
        ts = str(row["datetime"])[11:16]
        mfe = sim.get("mfe", 0)
        mae = sim.get("mae", 0)
        mark = ""
        if k == i:
            mark = " << ENTRY"
        print(f"  {k:>4} {ts:>17} {row['high']:>9.2f} {row['low']:>9.2f} {row['close']:>9.2f} {'':>7} {'':>7} | {str(row.get('main_regime',''))[:12]}/{str(row.get('sub_classifier',''))[:20]}{mark}")
