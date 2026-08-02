import json

old = [json.loads(l) for l in open('C:/Users/DELL/AppData/Local/Temp/micro_BEFORE_ITER34.jsonl', encoding='utf-8')]
new = [json.loads(l) for l in open('trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl', encoding='utf-8')]
old = {r['trade_date']: r for r in old}
new = {r['trade_date']: r for r in new}

for d in ('2024-08-26', '2024-09-11'):
    print('=' * 80)
    for tag, recs in (('OLD', old), ('NEW', new)):
        r = recs[d]
        p = r.get('execution_plan', {})
        det = {}
        for s in r.get('full_snapshots', []):
            if s.get('bar_idx') == r.get('selected_bar'):
                det = s.get('detail', {}); break
        print('--- %s %s bar=%s exec=%s out=%s pnl=%.2f' % (tag, d, r.get('selected_bar'), p.get('execution_type'), r['simulation']['outcome'], r['simulation'].get('pnl', 0)))
        print('    l=%.4f m=%.4f s=%.4f r=%.4f c=%.4f' % (p.get('limit_score', 0), p.get('market_score', 0), p.get('stop_score', 0), p.get('retracement_prob', 0), p.get('continuation_prob', 0)))
        print('    det timing=%.2f rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f mom=%s exp=%s struct=%s sweep=%s reclaim=%s' % (
            det.get('timing', -1), det.get('rejection_long', 0), det.get('rejection_short', 0), det.get('acceptance_long', 0), det.get('acceptance_short', 0),
            det.get('momentum_label'), det.get('expansion_label'), det.get('struct_label'), det.get('sweep_type'), det.get('sweep_reclaim')))
        print('    reasoning:', str(p.get('reasoning', ''))[:200])

print()
print('=' * 80)
print('09-14 candidate analysis (old run):')
r = old['2024-09-14']
for s in r.get('full_snapshots', []):
    det = s.get('detail', {})
    print('  bar %s: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f mom=%s exp=%s struct=%s sweep=%s reclaim=%s liq_l=%.2f liq_s=%.2f' % (
        s.get('bar_idx'), det.get('rejection_long', 0), det.get('rejection_short', 0), det.get('acceptance_long', 0), det.get('acceptance_short', 0),
        det.get('momentum_label'), det.get('expansion_label'), det.get('struct_label'), det.get('sweep_type'), det.get('sweep_reclaim'),
        det.get('liquidity_long', 0), det.get('liquidity_short', 0)))
print('  selected:', r.get('selected_bar'), r.get('direction'), 'exec', r.get('execution_plan', {}).get('execution_type'))
print('  CF:', r.get('counterfactual_plan', {}).get('execution_type'), r.get('counterfactual_simulation', {}).get('outcome'), r.get('counterfactual_simulation', {}).get('pnl'))
