"""Deep-dive remaining ITER_36 loss data: structural levels, features, fills."""
import pandas as pd
import numpy as np
from trading_engine.backtest import prepare_data

df, htf = prepare_data('2024-07-21', '2024-10-16')
if 'datetime' not in df.columns:
    df = df.reset_index()
df['_dt'] = pd.to_datetime(df['datetime'])
df['_date'] = df['_dt'].dt.date

# 1) 09-24 bar 4248: structural levels & features
print('=== 09-24 bar 4248 ===')
for col in ['swing_high_level', 'swing_low_level', 'strong_high', 'strong_low',
            'price_pos_20', 'price_pos_50', 'disp_pct', 'bb_width_pct',
            'lr_slope_z', 'atr', 'body_ratio', 'range_atr']:
    if col in df.columns:
        v = df[col].iloc[4248]
        print(f'  {col} = {v}')
    else:
        print(f'  {col} = MISSING COLUMN')
# structural candidates in 100-bar window before 4248
w = df.iloc[max(0, 4248-100):4248]
print('  swing_high_level values > 2638 in window:', sorted(w['swing_high_level'].dropna().unique())[-8:] if 'swing_high_level' in w.columns else 'n/a')
print('  recent highs last 30 bars:', [round(x,2) for x in df['high'].iloc[4218:4248].tolist()[-10:]])

# 2) 10-05 bar 5046: fill & features
print()
print('=== 10-05 bar 5046 ===')
for col in ['price_pos_20', 'price_pos_50', 'disp_pct', 'bb_width_pct', 'lr_slope_z', 'atr']:
    if col in df.columns:
        print(f'  {col} = {df[col].iloc[5046]}')
print('  bars 5046-5065 (post-selection):')
for i in range(5046, 5066):
    if i < len(df):
        t = str(df['_dt'].iloc[i])[:16]
        print(f'  bar {i} {t} o={df["open"].iloc[i]:.2f} h={df["high"].iloc[i]:.2f} l={df["low"].iloc[i]:.2f} c={df["close"].iloc[i]:.2f}')

# 3) 10-04 bar 4984: swept level & features
print()
print('=== 10-04 bar 4984 ===')
for col in ['swing_high_level', 'swing_low_level', 'strong_high', 'strong_low', 'atr']:
    if col in df.columns:
        print(f'  {col} = {df[col].iloc[4984]}')
print('  last 10 bars highs:', [round(x,2) for x in df['high'].iloc[4974:4985].tolist()])
print('  swing_high_level around bar 4984:', [round(x,2) for x in df['swing_high_level'].iloc[4960:4990].dropna().tolist()[-8:]] if 'swing_high_level' in df.columns else 'n/a')
