"""
Extract full simulation diagnostics for every loss trade.
"""
import json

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
        continue
    
    d = trades[dt]
    sim = d['simulation']
    
    print(f"\n{'='*100}")
    print(f"{dt} | {d['direction']} {sim['exec_type']} | {sim['outcome']} | PnL={sim['pnl']:+.2f}")
    print(f"{'='*100}")
    
    # Bar timing
    print(f"\n  BAR: idx={sim['bar_idx']} time={sim['bar_time']}")
    print(f"  ENTRY: price={sim['entry_price']:.2f} SL={sim['stop_loss']:.2f} TP={sim['take_profit']:.2f}")
    print(f"  EXIT: price={sim['exit_price']:.2f} mfe={sim['mfe']:.2f} mae={sim['mae']:.2f}")
    
    # Structure/regime
    print(f"  STRUCTURE: struct={sim['struct_label']} regime={sim['main_regime']} sub_clf={sim['sub_classifier']}")
    print(f"  SESSION: {sim['session_label']}  tier={sim['setup_tier']}  zone={sim['zone_type']}")
    
    # Scores  
    print(f"  SCORES: structure={sim['structure_score']:.3f} character={sim['character_score']:.3f} "
          f"location={sim['location_score']:.3f} liquidity={sim['liquidity_score']:.3f} "
          f"exhaustion={sim['exhaustion_score']:.3f}")
    print(f"  OPPORTUNITY: {sim['opportunity_score']:.3f}  narrative_mult={sim['narrative_mult']:.3f}")
    print(f"  LONG penalty={sim['long_penalty']:.3f}  SHORT penalty={sim['short_penalty']:.3f}")
    
    # Rejection/acceptance
    print(f"  REJECTION: long={sim['rejection_long']:.4f} short={sim['rejection_short']:.4f} label={sim['rejection_label']}")
    print(f"  ACCEPTANCE: long={sim['acceptance_long']:.4f} short={sim['acceptance_short']:.4f}")
    
    # Momentum/exhaustion
    print(f"  MOMENTUM: {sim['momentum_label']}")
    print(f"  EXHAUSTION: long={sim['exhaustion_long']:.4f} short={sim['exhaustion_short']:.4f} label={sim['exhaustion_label']}")
    
    # Expansion/compression
    print(f"  EXPANSION: long={sim['expansion_long']:.4f} short={sim['expansion_short']:.4f} label={sim['expansion_label']}")
    print(f"  COMPRESSION: {sim['compression_label']}")
    
    # Timing
    print(f"  TIMING: {sim['timing']:.4f}")
    
    # Execution plan
    print(f"  EXECUTION: exec_type={sim['exec_type']} exec_confidence={sim['exec_confidence']:.3f}")
    print(f"    limit_score={sim['limit_score']:.3f} market_score={sim['market_score']:.3f} stop_score={sim['stop_score']:.3f}")
    print(f"    retracement_prob={sim['retracement_prob']:.3f} continuation_prob={sim['continuation_prob']:.3f}")
    print(f"    exec_reasoning={sim.get('exec_reasoning','N/A')}")
    print(f"    fill_delay_bars={sim['fill_delay_bars']}")
    
    # Counterfactual
    cf = d['counterfactual_simulation']
    if cf and cf.get('pnl', 0) != 0:
        print(f"\n  *** COUNTERFACTUAL: {cf['direction']} {cf['exec_type']} PnL={cf['pnl']:+.2f}")
        print(f"      CF entry={cf['entry_price']:.2f} SL={cf['stop_loss']:.2f} TP={cf['take_profit']:.2f}")
        print(f"      CF mfe={cf['mfe']:.2f} mae={cf['mae']:.2f}")
    elif cf:
        print(f"\n  *** COUNTERFACTUAL: {cf.get('direction','?')} {cf.get('exec_type','?')} PnL={cf.get('pnl',0):+.2f}")
    
    # Full snapshots to compare if available
    full = d.get('full_snapshots', [])
    if full:
        print(f"\n  FULL SNAPSHOTS:")
        for bar_idx, shot in enumerate(full):
            if shot is None:
                continue
            dir_info = shot.get('direction_info', {})
            print(f"    Bar {shot.get('bar_idx')}: LONG={dir_info.get('long',0):.3f} SHORT={dir_info.get('short',0):.3f}")
            print(f"      exec: limit={shot.get('limit_score',0):.3f} market={shot.get('market_score',0):.3f} stop={shot.get('stop_score',0):.3f}")
            print(f"      rej: L={shot.get('rejection_long',0):.4f} S={shot.get('rejection_short',0):.4f}")
            print(f"      acc: L={shot.get('acceptance_long',0):.4f} S={shot.get('acceptance_short',0):.4f}")
            print(f"      exp: L={shot.get('expansion_long',0):.4f} S={shot.get('expansion_short',0):.4f}")
            print(f"      struct={shot.get('struct_label','?')} timing={shot.get('timing',0):.4f}")

print(f"\n{'='*100}")
print("DONE")
