import json

new = [json.loads(l) for l in open('trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl', encoding='utf-8')]
new = {r['trade_date']: r for r in new}

for d in ('2024-08-26', '2024-09-06', '2024-09-11'):
    r = new[d]
    p = r.get('execution_plan', {})
    print('=== %s bar=%s dir=%s exec=%s out=%s pnl=%.2f | l=%.4f m=%.4f s=%.4f r=%.4f c=%.4f' % (
        d, r.get('selected_bar'), r.get('direction'), p.get('execution_type'),
        r['simulation']['outcome'], r['simulation'].get('pnl', 0),
        p.get('limit_score', 0), p.get('market_score', 0), p.get('stop_score', 0),
        p.get('retracement_prob', 0), p.get('continuation_prob', 0)))
    det = {}
    for s in r.get('full_snapshots', []):
        if s.get('bar_idx') == r.get('selected_bar'):
            det = s.get('detail', {}); break
    print('  det: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f mom=%s exp=%s struct=%s sweep=%s reclaim=%s tim=%.2f sub=%s' % (
        det.get('rejection_long', 0), det.get('rejection_short', 0),
        det.get('acceptance_long', 0), det.get('acceptance_short', 0),
        det.get('momentum_label'), det.get('expansion_label'), det.get('struct_label'),
        det.get('sweep_type'), det.get('sweep_reclaim'), det.get('timing', 0), r.get('sub_classifier')))
    print('  reasoning:', str(p.get('reasoning', ''))[:160])

# For 09-11: show top candidates to see why direction flipped
r = new['2024-09-11']
print()
print('=== 09-11 top candidates (tradeability-oriented) ===')
# print all snapshots sorted by max(score_l, score_s)
snaps = sorted(r.get('full_snapshots', []), key=lambda s: -max(s.get('score_long', 0), s.get('score_short', 0)))[:12]
for s in snaps:
    det = s.get('detail', {})
    print('  bar %s: L=%.3f S=%.3f | rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f mom=%s exp=%s sweep=%s reclaim=%s' % (
        s.get('bar_idx'), s.get('score_long', 0), s.get('score_short', 0),
        det.get('rejection_long', 0), det.get('rejection_short', 0),
        det.get('acceptance_long', 0), det.get('acceptance_short', 0),
        det.get('momentum_label'), det.get('expansion_label'),
        det.get('sweep_type'), det.get('sweep_reclaim')))
