import json
import pandas as pd
from trading_engine.backtest import prepare_data

df, htf = prepare_data('2024-08-26', '2024-09-18')
dt = pd.to_datetime(df['datetime'])
sub = df[dt.dt.date.astype(str) == '2024-08-27']
print('=== 08-27 price action (bars 95-135) ===')
for i in range(len(sub)):
    idx = sub.index[i]
    if 95 <= idx <= 135:
        ts = dt.iloc[idx]
        print('bar %s %s close=%.2f hi=%.2f lo=%.2f' % (idx, str(ts)[11:16], df['close'].iloc[idx], df['high'].iloc[idx], df['low'].iloc[idx]))

new = [json.loads(l) for l in open('trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl', encoding='utf-8')]
r = [x for x in new if x['trade_date'] == '2024-08-27'][0]
print()
print('=== NEW 08-27 trade ===')
print('bar=%s dir=%s exec=%s entry=%.2f sl=%.2f tp=%.2f out=%s pnl=%.2f mfe=%.2f mae=%.2f' % (
    r['selected_bar'], r['direction'], r['execution_plan']['execution_type'],
    r.get('entry_price', 0), r.get('stop_loss', 0), r.get('take_profit', 0),
    r['simulation']['outcome'], r['simulation'].get('pnl', 0),
    r['simulation'].get('mfe', 0), r['simulation'].get('mae', 0)))
atr = None
p = r.get('execution_plan', {})
print('plan entry=%.2f (limit target)' % p.get('entry_price', 0))
