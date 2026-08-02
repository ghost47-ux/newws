import json
import pandas as pd
from trading_engine.backtest import prepare_data

# New records for the changed trades
recs = [json.loads(l) for l in open('trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl', encoding='utf-8')]
for r in recs:
    if r['trade_date'] in ('2024-08-26', '2024-09-11', '2024-09-07', '2024-08-31', '2024-09-14', '2024-09-18'):
        p = r.get('execution_plan', {})
        print('=== %s dir=%s bar=%s exec=%s out=%s pnl=%.2f | r=%.2f c=%.2f | tim=%.2f exp_flip=%s' % (
            r['trade_date'], r['direction'], r.get('selected_bar'), p.get('execution_type'),
            r['simulation']['outcome'], r['simulation'].get('pnl', 0), p.get('retracement_prob', 0),
            p.get('continuation_prob', 0), r.get('timing', 0), r.get('exhaustion_flipped')))
        print('   reasoning:', str(p.get('reasoning', ''))[:250])
        det = {}
        for s in r.get('full_snapshots', []):
            if s.get('bar_idx') == r.get('selected_bar'):
                det = s.get('detail', {}); break
        print('   det: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f mom=%s exp=%s struct=%s sweep=%s reclaim=%s sub=%s' % (
            det.get('rejection_long', 0), det.get('rejection_short', 0), det.get('acceptance_long', 0), det.get('acceptance_short', 0),
            det.get('momentum_label'), det.get('expansion_label'), det.get('struct_label'), det.get('sweep_type'), det.get('sweep_reclaim'), r.get('sub_classifier')))

# Price action around key bars
df, htf = prepare_data('2024-08-26', '2024-09-18')
print()
print('=== PRICE ACTION ===')
targets = {'2024-08-31': 458, '2024-09-14': 1369, '2024-09-07': 907, '2024-08-26': 44, '2024-09-11': 1109}
for d, bar in targets.items():
    sub = df[pd.to_datetime(df['datetime']).dt.date.astype(str) == d]
    if len(sub) == 0:
        print('no bars for', d); continue
    # find position of bar in sub
    pos = list(sub.index).index(bar) if bar in list(sub.index) else None
    print('--- %s bar %s pos %s (n=%d)' % (d, bar, pos, len(sub)))
    start = max(0, (pos - 2) if pos else 0)
    for i in range(start, min(len(sub), (pos + 12) if pos else 12)):
        idx = sub.index[i]
        ts = pd.to_datetime(df['datetime'].iloc[idx])
        print('  bar %s %s close=%.2f hi=%.2f lo=%.2f' % (idx, str(ts)[11:16], df['close'].iloc[idx], df['high'].iloc[idx], df['low'].iloc[idx]))
