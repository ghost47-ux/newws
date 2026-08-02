import json

recs = [json.loads(l) for l in open(
    'trading_engine/results/micro_backtest_2024-09-19_to_2024-10-16.jsonl', encoding='utf-8')]
wins = losses = miss = 0
tot = 0.0
print('%-10s %-5s %-4s %-10s %8s | %-8s %8s %8s' % ('date', 'dir', 'bar', 'outcome', 'pnl', 'exec', 'cf_pnl', 'cf_out'))
for r in sorted(recs, key=lambda x: x['trade_date']):
    sim = r.get('simulation', {})
    cfs = r.get('counterfactual_simulation', {})
    out = sim.get('outcome')
    pnl = sim.get('pnl', 0)
    tot += pnl
    if out == 'TP':
        wins += 1
    elif out == 'SL':
        losses += 1
    else:
        miss += 1
    print('%-10s %-5s %-4d %-10s %8.2f | %-8s %8.2f %8s' % (
        r['trade_date'], r.get('direction'), r.get('selected_bar'), out, pnl,
        sim.get('exec_type'), cfs.get('pnl', 0), cfs.get('outcome')))
print()
filled = wins + losses
print('SET: TP=%d SL=%d MISS/UNFILL=%d TotalPnL=%.2f WR(filled)=%.1f%%' % (
    wins, losses, miss, tot, 100 * wins / filled if filled else 0))
