"""
Extract detailed diagnostic data for every loss trade.
For each loss, determine if the opposite direction would have been profitable (SL↔TP swap test).
"""
import json
import sys
from collections import OrderedDict

fpath = 'trading_engine/results/micro_backtest_2024-07-01_to_2025-03-31.jsonl'
loss_dates = ['2024-07-05','2024-07-12','2024-07-15','2024-07-19','2024-07-20','2024-07-22','2024-07-23']

trades = {}
with open(fpath, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        dt = d['trade_date']
        if dt in loss_dates:
            trades[dt] = d

for dt in loss_dates:
    if dt not in trades:
        print(f"\n{'='*100}")
        print(f"MISSING: {dt}")
        continue
    
    d = trades[dt]
    sim = d['simulation']
    cf = d['counterfactual_simulation']
    
    print(f"\n{'='*100}")
    print(f"{dt} | SELECTED: {d['direction']} {sim.get('exec_type','?')} | OUTCOME: {sim.get('outcome','?')} | PnL: {sim.get('pnl',0):+.2f}")
    print(f"{' '*(len(dt)+2)} | COUNTERFACTUAL: {d.get('counterfactual_direction','?')} {cf.get('exec_type','?')} | PnL: {cf.get('pnl',0):+.2f}")
    
    # Top 8 candidates
    top = d.get('scorer_snapshot_top', [])
    print(f"\n  Top candidates:")
    for i, c in enumerate(top):
        print(f"    C{i}: {c.get('direction','?'):6s} score={c.get('score',0):.3f} exec={c.get('exec_type','?'):6s} "
              f"outcome={c.get('outcome','?'):20s} pnl={c.get('pnl',0):+.2f} "
              f"struct={c.get('struct_label','?'):20s} rej={c.get('rejection_label','?'):20s}")

    # Key diagnostics
    sim_entry = sim.get('entry_price', 0)
    sim_sl = sim.get('stop_loss', 0)
    sim_tp = sim.get('take_profit', 0)
    cf_entry = cf.get('entry_price', 0)
    cf_sl = cf.get('stop_loss', 0)
    cf_tp = cf.get('take_profit', 0)
    
    print(f"\n  Simulated entry={sim_entry:.2f} SL={sim_sl:.2f} TP={sim_tp:.2f}")
    print(f"  Counterfactual entry={cf_entry:.2f} SL={cf_sl:.2f} TP={cf_tp:.2f}")
    
    # Check bar diagnostic data that might be in the record
    bar_data = d.get('selected_bar_data', {})
    if bar_data:
        print(f"\n  Selected bar diagnostics:")
        for k, v in bar_data.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")
    
    # Also print full keys of the record for debugging
    record_keys = list(d.keys())
    sim_keys = list(sim.keys()) if sim else []
    cf_keys = list(cf.keys()) if cf else []
    print(f"\n  Record keys: {record_keys}")
    print(f"  Simulation keys: {sim_keys}")
    print(f"  CF keys: {cf_keys}")

print(f"\n{'='*100}")
print("DONE - Analysis complete")
print(f"{'='*100}")
