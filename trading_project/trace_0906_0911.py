import pandas as pd
from collections import Counter
from trading_engine.backtest import prepare_data
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.opportunity import _select_best_trade_candidate, _check_exhaustion_override, _tradeability_score
from trading_engine.config import OPPORTUNITY as OPTY

df, htf = prepare_data('2024-08-26', '2024-09-18')
dt = pd.to_datetime(df['datetime'])
close_utc = OPTY.get("session_close_utc", 22)
open_utc = OPTY.get("session_open_utc", 6)

def run_day(day_str):
    day = pd.Timestamp(day_str)
    day_idxs = [i for i in range(len(df)) if dt.iloc[i].date() == day.date()]
    session_idxs = [i for i in day_idxs if open_utc <= dt.iloc[i].hour < close_utc]
    if not session_idxs:
        session_idxs = day_idxs
    day_records = [dict(
        bar_idx=i, bar_time=df['datetime'].iloc[i],
        main_regime=str(df['main_regime'].iloc[i]),
        sub_classifier=str(df['sub_classifier'].iloc[i]),
        regime_score=float(df['regime_score'].iloc[i]),
        session_label=str(df['session_label'].iloc[i]) if 'session_label' in df.columns else 'default',
    ) for i in session_idxs]
    day_htf = float(htf.iloc[session_idxs].median())
    # session_records filter (same as select_daily_trade)
    session_records = [r for r in day_records
                       if r.get("main_regime", "") != "WARMUP"
                       and r.get("session_label", "") != "dead_zone"]
    if not session_records:
        session_records = day_records
    sub_clfs = [r.get("sub_classifier", "BALANCED_ROTATION") for r in session_records]
    main_regs = [r.get("main_regime", "RANGING") for r in session_records]
    sub_clf = Counter(sub_clfs).most_common(1)[0][0]
    main_reg = Counter(main_regs).most_common(1)[0][0]
    if sub_clf == "TRENDING" and main_reg == "RANGING":
        sub_clf = "BALANCED_ROTATION"
    scorer = DynamicOpportunityScorer(df, sub_classifier=sub_clf, htf_slope_pct=day_htf, main_regime=main_reg)
    min_bars = OPTY.get("min_bars_before_selection", 8)
    skip_warmup = min_bars // 2 if len(session_records) >= min_bars else 0
    for k, r in enumerate(session_records):
        if k < skip_warmup:
            continue
        scorer.update(r['bar_idx'])
    candidates = scorer.get_top_candidates(n=len(scorer._candidates))
    best = scorer.get_best()
    best['tradeability'] = _tradeability_score(best['score'], best['detail'], best['direction'], day_htf)
    bc = _select_best_trade_candidate(candidates, day_htf)
    if bc:
        s, d, idx, det, tr = bc
        best = dict(bar_idx=idx, score=s, direction=d, sub_classifier=sub_clf, detail=det, tradeability=tr)
    exh, opp = _check_exhaustion_override(best, candidates, day_htf)
    print('=== %s day_htf=%.4f sub=%s reg=%s' % (day_str, day_htf, sub_clf, main_reg))
    print('  selected: bar=%s %s score=%.3f tr=%.3f | exhaustion=%s' % (best['bar_idx'], best['direction'], best['score'], best['tradeability'], exh))
    if opp:
        print('  opposite: bar=%s %s tr=%.3f' % (opp[3], opp[2], opp[0]))
    det = best['detail']
    print('  det: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f mom=%s exp=%s struct=%s sweep=%s reclaim=%s' % (
        det.get('rejection_long', 0), det.get('rejection_short', 0), det.get('acceptance_long', 0), det.get('acceptance_short', 0),
        det.get('momentum_label'), det.get('expansion_label'), det.get('struct_label'), det.get('sweep_type'), det.get('sweep_reclaim')))
    # ITER_34 evaluation on the trade dict fields
    direction = best['direction']
    _rej_dir = det.get('rejection_long', 0.0) if direction == 'LONG' else det.get('rejection_short', 0.0)
    _acc_dir = det.get('acceptance_long', 0.0) if direction == 'LONG' else det.get('acceptance_short', 0.0)
    _mom = str(det.get('momentum_label', '')).upper()
    _exp = str(det.get('expansion_label', '')).upper()
    _struct = str(det.get('struct_label', '')).upper()
    _mom_conf = ('BULLISH' in _mom) if direction == 'LONG' else ('BEARISH' in _mom)
    _exp_conf = ('BULLISH' in _exp) if direction == 'LONG' else ('BEARISH' in _exp)
    _opp_struct = ('BOS_BEARISH' in _struct) if direction == 'LONG' else ('BOS_BULLISH' in _struct)
    _opp_mom = ('BEARISH' in _mom) if direction == 'LONG' else ('BULLISH' in _mom)
    _running = (_rej_dir >= 0.88 and (_acc_dir < 0.55 or _mom_conf) and not (_opp_struct or _opp_mom))
    _confirmed = (_acc_dir >= 0.65 and _mom_conf and _exp_conf and not _opp_struct)
    print('  ITER_34: _rej_dir=%.2f _acc_dir=%.2f _running=%s _confirmed=%s' % (_rej_dir, _acc_dir, _running, _confirmed))
    print()

run_day('2024-09-06')
run_day('2024-09-11')
