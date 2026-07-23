#!/usr/bin/env python3
import os
import pandas as pd

RESULT_CSV = 'trading_engine/results/trades_ITER_16_LIMIT_ADJ_IS.csv'
OUT_ANNOT = 'trading_engine/results/losses_annotated_ITER_16.csv'
OUT_SUM = 'trading_engine/results/loss_summary_ITER_16.csv'

os.chdir(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(RESULT_CSV)
# ensure types
for c in ['mfe','mae','pnl','entry_efficiency','htf_slope']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

losses = df[df['win'] == False].copy()

# diagnostic flags

def htf_contradicts(row):
    # htf_slope threshold heuristic
    try:
        s = float(row.get('htf_slope', 0))
    except:
        s = 0
    if row['direction'] == 'LONG' and s < -0.38:
        return True
    if row['direction'] == 'SHORT' and s > 0.38:
        return True
    return False

losses['direction_right'] = losses.apply(lambda r: (r.get('mfe', 0) > abs(r.get('mae', 0))), axis=1)
losses['timing_mae_gt_mfe'] = losses.apply(lambda r: (r.get('mae', 0) > r.get('mfe', 0)), axis=1)
losses['early_market_entry'] = losses.apply(lambda r: (r.get('exec_type','').upper()=='MARKET' and r['timing_mae_gt_mfe'] and r['direction_right']), axis=1)
losses['stop_false_breakout'] = losses.apply(lambda r: (r.get('exec_type','').upper()=='STOP' and r.get('outcome','')=='SL' and r['timing_mae_gt_mfe']), axis=1)
losses['htf_contradict'] = losses.apply(htf_contradicts, axis=1)
# execution-quality flag: low entry efficiency + timing error
losses['poor_entry_efficiency'] = losses.apply(lambda r: (r.get('entry_efficiency',1.0) < 0.98 and r['timing_mae_gt_mfe']), axis=1)

# high-impact groups detection
losses['high_impact'] = losses['sub_classifier'].isin(['COMPRESSION_SQUEEZE','BALANCED_ROTATION','ACCELERATING'])

# Compose an inferred root cause label

def infer_cause(r):
    if r['direction_right'] and r['timing_mae_gt_mfe']:
        if r['early_market_entry']:
            return 'timing_early_market'
        if r['stop_false_breakout']:
            return 'stop_false_breakout'
        if r['poor_entry_efficiency']:
            return 'poor_entry_efficiency'
        return 'timing_issue'
    if not r['direction_right']:
        # direction wrong
        if r['htf_contradict']:
            return 'direction_wrong_htf_contradict'
        return 'direction_wrong'
    return 'other'

losses['inferred_cause'] = losses.apply(infer_cause, axis=1)

# save annotated losses
losses.to_csv(OUT_ANNOT, index=False)

# produce summary counts by cause and sub_classifier
summary = losses.groupby(['inferred_cause','sub_classifier']).size().reset_index(name='count')
summary.to_csv(OUT_SUM, index=False)

print('Annotated losses saved to', OUT_ANNOT)
print('Summary saved to', OUT_SUM)
print('\nTop causes overall:')
print(losses['inferred_cause'].value_counts().head(20))
print('\nTop sub_classifiers for timing_early_market:')
print(losses[losses['inferred_cause']=='timing_early_market']['sub_classifier'].value_counts().head(20))
