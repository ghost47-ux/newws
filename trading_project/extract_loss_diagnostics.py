import json

with open('trading_engine/results/micro_backtest_2024-08-01_to_2025-03-31.jsonl') as f:
    for line in f:
        d = json.loads(line)
        if d['trade_date'] not in ['2024-08-01', '2024-08-03', '2024-08-13', '2024-08-14', '2024-08-17']:
            continue
        
        dt = d['trade_date']
        s = d['simulation']
        
        print(f'\n===== {dt} =====')
        
        fields = ['bar_idx','direction','exec_type','outcome','pnl',
            'entry_price','stop_loss','take_profit','mfe','mae','bars_held',
            'htf_slope','timing','session_label','setup_tier',
            'main_regime','sub_classifier','struct_label','momentum_label','rejection_label',
            'rejection_long','rejection_short','acceptance_long','acceptance_short',
            'expansion_long','expansion_short','continuation_prob','retracement_prob',
            'location_long','location_short','liquidity_long','liquidity_short',
            'sweep_reclaim','boe_signal',
            'market_score','limit_score','stop_score',
            'price_position_50','price_position_100'
        ]
        for fld in fields:
            val = s.get(fld, 'N/A')
            print(f'  {fld} = {val}')
        
        print()
        
        # Top candidates
        top = d.get('scorer_snapshot_top', [])
        print('Top 5 candidates:')
        for i, cand in enumerate(top[:5]):
            det = cand.get('detail', {})
            bar = cand.get('bar_idx', '?')
            direction = cand.get('direction', '?')
            score = cand.get('score', 0)
            td = det.get('tradeability_score', '?')
            regime = det.get('main_regime', '?')
            sub = det.get('sub_classifier', '?')
            strukt = det.get('struct_label', '?')
            mom = det.get('momentum_label', '?')
            rej = det.get('rejection_label', '?')
            print(f'  C{i}: bar={bar} dir={direction} sc={score:.4f} trade={td} regime={regime} sub={sub} struct={strukt} mom={mom} rej={rej}')
        
        # Check override info
        ov = d.get('exhaustion_override', {})
        if ov:
            print(f'  OVERRIDE: {ov}')
        
        print()
