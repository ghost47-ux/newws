"""
Deep analysis: For each of the 6 profitable-swap losses, extract
all available conditions to understand WHY the opposite direction
would have been the correct trade.
"""
import json

fpath = 'trading_engine/results/micro_backtest_2024-07-01_to_2025-03-31.jsonl'
loss_dates = ['2024-07-05','2024-07-12','2024-07-15','2024-07-19','2024-07-20','2024-07-23']

trades = {}
with open(fpath, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['trade_date'] in loss_dates:
            trades[d['trade_date']] = d

for dt in loss_dates:
    if dt not in trades:
        continue
    d = trades[dt]
    sim = d['simulation']
    
    print(f"\n{'='*100}")
    print(f"{dt} | SIMULATED: {d['direction']} {sim['exec_type']} | PnL={sim['pnl']:+.2f}")
    print(f"{'='*100}")
    
    # All trade-level keys
    print(f"\n  TRADE KEYS (non-simulation):")
    for k in ['selected_bar','direction','entry_price','stop_loss','take_profit','composite',
              'setup_tier','sub_classifier','scorer_htf','struct_label','rejection_label']:
        print(f"    {k}: {d.get(k, 'N/A')}")
    
    # Simulation data
    print(f"\n  SIMULATION:")
    sim_fields = ['bar_idx','bar_time','direction','entry_price','stop_loss','take_profit',
                  'outcome','pnl','mfe','mae','bars_held','entry_efficiency',
                  'exec_type','exec_confidence','limit_score','market_score','stop_score',
                  'retracement_prob','continuation_prob','exec_reasoning',
                  'rejection_long','rejection_short','rejection_label',
                  'acceptance_long','acceptance_short',
                  'expansion_long','expansion_short','expansion_label',
                  'exhaustion_long','exhaustion_short','exhaustion_label',
                  'momentum_label','compression_label','struct_label',
                  'timing','htf_slope','scorer_sub_clf',
                  'structure_score','character_score','location_score',
                  'liquidity_score','exhaustion_score',
                  'long_penalty','short_penalty','narrative_mult',
                  'main_regime','sub_classifier','session_label',
                  'zone_type','sweep_type','sweep_reclaim',
                  'setup_tier','setup_scenario','setup_state','setup_quality']
    for k in sim_fields:
        val = sim.get(k, 'N/A')
        if isinstance(val, float):
            print(f"    {k}: {val:.4f}")
        else:
            print(f"    {k}: {val}")
    
    # Top candidates
    top = d.get('scorer_snapshot_top', [])
    if top:
        print(f"\n  TOP 5 CANDIDATES:")
        for i, c in enumerate(top):
            bd = c.get('detail', {})
            print(f"    C{i}: {c.get('direction','?'):6s} score={c.get('score',0):.3f} "
                  f"exec={c.get('exec_type','?'):6s} "
                  f"rej_L={bd.get('rejection_long',0):.3f} rej_S={bd.get('rejection_short',0):.3f} "
                  f"acc_L={bd.get('acceptance_long',0):.3f} acc_S={bd.get('acceptance_short',0):.3f} "
                  f"exp_L={bd.get('expansion_long',0):.3f} exp_S={bd.get('expansion_short',0):.3f} "
                  f"str={bd.get('struct_label','?'):20s} htf={bd.get('htf_slope',0):.3f} "
                  f"timing={bd.get('timing',0):.3f}")

print(f"\n{'='*100}")
print("DONE")
