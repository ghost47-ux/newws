import pandas as pd
from trading_engine.backtest import prepare_data
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.opportunity import _select_best_trade_candidate, _check_exhaustion_override, _tradeability_score
from trading_engine.config import OPPORTUNITY as OPTY

df, htf = prepare_data('2024-08-26', '2024-09-18')
dt = pd.to_datetime(df['datetime'])
day = pd.Timestamp('2024-08-27')
close_utc = OPTY.get("session_close_utc", 22)
open_utc = OPTY.get("session_open_utc", 6)
day_idxs = [i for i in range(len(df)) if dt.iloc[i].date() == day.date()]
session_idxs = [i for i in day_idxs if open_utc <= dt.iloc[i].hour < close_utc]
if not session_idxs:
    session_idxs = day_idxs
day_records = []
for i in session_idxs:
    day_records.append(dict(
        bar_idx=i, bar_time=df['datetime'].iloc[i],
        main_regime=str(df['main_regime'].iloc[i]),
        sub_classifier=str(df['sub_classifier'].iloc[i]),
        regime_score=float(df['regime_score'].iloc[i]),
        session_label=str(df['session_label'].iloc[i]) if 'session_label' in df.columns else 'default',
    ))
day_htf = float(htf.iloc[session_idxs].median())
print('day_htf=%.4f n_session_bars=%d' % (day_htf, len(session_idxs)))

from collections import Counter
sub_clfs = [r.get("sub_classifier", "BALANCED_ROTATION") for r in day_records]
main_regs = [r.get("main_regime", "RANGING") for r in day_records]
sub_clf = Counter(sub_clfs).most_common(1)[0][0]
main_reg = Counter(main_regs).most_common(1)[0][0]
if sub_clf == "TRENDING" and main_reg == "RANGING":
    sub_clf = "BALANCED_ROTATION"
print('sub_clf=%s main_reg=%s' % (sub_clf, main_reg))

scorer = DynamicOpportunityScorer(df, sub_classifier=sub_clf, htf_slope_pct=day_htf, main_regime=main_reg)
min_bars = OPTY.get("min_bars_before_selection", 8)
skip_warmup = min_bars // 2 if len(session_records := day_records) >= min_bars else 0
for k, r in enumerate(day_records):
    if k < skip_warmup:
        continue
    scorer.update(r['bar_idx'])

candidates = scorer.get_top_candidates(n=len(scorer._candidates))
print('\nraw best (scorer.get_best):', scorer.get_best()['bar_idx'], scorer.get_best()['direction'], round(scorer.get_best()['score'], 3))

print('\n=== top 15 by raw score ===')
for score, direction, idx, detail in sorted(candidates, key=lambda c: -c[0])[:15]:
    print('  bar %s %-5s score=%.3f' % (idx, direction, score))

print('\n=== top 12 by tradeability ===')
ranked = sorted(((t, s, d, i, det) for s, d, i, det in candidates for t in [_tradeability_score(s, det, d, day_htf)]), key=lambda x: -x[0])[:12]
for t, s, d, i, det in ranked:
    print('  bar %s %-5s score=%.3f tr=%.3f' % (i, d, s, t))

best_candidate = _select_best_trade_candidate(candidates, day_htf)
if best_candidate:
    score, direction, idx, detail, tradeability = best_candidate
    print('\nbest_candidate (tradeability): bar=%s %s score=%.3f tr=%.3f' % (idx, direction, score, tradeability))
    print('  detail: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f mom=%s exp=%s struct=%s sweep=%s reclaim=%s' % (
        detail.get('rejection_long', 0), detail.get('rejection_short', 0), detail.get('acceptance_long', 0), detail.get('acceptance_short', 0),
        detail.get('momentum_label'), detail.get('expansion_label'), detail.get('struct_label'), detail.get('sweep_type'), detail.get('sweep_reclaim')))

    best = dict(bar_idx=idx, score=score, direction=direction, sub_classifier=sub_clf, detail=detail, tradeability=tradeability)
    exhausted, opp = _check_exhaustion_override(best, candidates, day_htf)
    print('\nexhaustion override fired:', exhausted)
    if opp:
        t, s, d, i, det = opp
        print('  opposite: bar=%s %s score=%.3f tr=%.3f' % (i, d, s, t))
