"""Compute same-bar synthetic opposite tradeability for the flip days."""
import pandas as pd
from trading_engine.backtest import prepare_data, DCFG, OPTY
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.opportunity import _tradeability_score, _select_best_trade_candidate

df, htf_series = prepare_data("2024-08-26", "2024-09-18")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_date"] = pd.to_datetime(df["datetime"]).dt.date
days = sorted(df["_date"].unique())
close_utc = DCFG["session_close_utc"]
open_utc = OPTY.get("session_open_utc", 6)

def build_synthetic(best):
    """Mirror the synthetic-opposite logic in _check_exhaustion_override."""
    detail = best.get("detail", {})
    score = best.get("score", 0.0)
    direction = best.get("direction")
    if not detail or best.get("bar_idx") is None:
        return None
    opp_detail = dict(detail)
    for pair in [("rejection_long", "rejection_short"),
                 ("expansion_long", "expansion_short"),
                 ("acceptance_long", "acceptance_short"),
                 ("structure_long", "structure_short"),
                 ("momentum_long", "momentum_short"),
                 ("exhaustion_long", "exhaustion_short"),
                 ("imbalance_long", "imbalance_short"),
                 ("liquidity_long", "liquidity_short"),
                 ("long_penalty", "short_penalty")]:
        key_l, key_s = pair
        val_l = float(opp_detail.get(key_l, 0.5))
        val_s = float(opp_detail.get(key_s, 0.5))
        opp_detail[key_l] = val_s
        opp_detail[key_s] = val_l
    opp_dir = "LONG" if direction == "SHORT" else "SHORT"
    adjusted = score * 0.85
    syn_tr = _tradeability_score(adjusted, opp_detail, opp_dir, day_htf)
    return syn_tr, adjusted, opp_dir, best["bar_idx"], opp_detail

for day in days:
    if str(day) not in ("2024-09-02", "2024-09-04", "2024-09-06", "2024-09-11"):
        continue
    global day_htf
    mask = df["_date"] == day
    day_idxs = df.index[mask].tolist()
    session_idxs = [i for i in day_idxs if open_utc <= pd.to_datetime(df["datetime"].iloc[i]).hour < close_utc]
    if not session_idxs:
        session_idxs = day_idxs
    day_records = [dict(
        bar_idx=i, bar_time=df["datetime"].iloc[i],
        main_regime=str(df["main_regime"].iloc[i]),
        sub_classifier=str(df["sub_classifier"].iloc[i]),
        regime_score=float(df["regime_score"].iloc[i]) if "regime_score" in df.columns else 0.0,
        session_label=str(df.get("session_label", pd.Series("default")).iloc[i]) if "session_label" in df.columns else "default",
    ) for i in session_idxs]
    sub_clf = pd.Series([r["sub_classifier"] for r in day_records]).mode().iloc[0]
    main_reg = pd.Series([r["main_regime"] for r in day_records]).mode().iloc[0]
    day_htf = float(htf_series.iloc[session_idxs].median())

    scorer = DynamicOpportunityScorer(df, sub_classifier=sub_clf, htf_slope_pct=day_htf, main_regime=main_reg)
    for r in day_records:
        scorer.update(r["bar_idx"])
    candidates = scorer.get_top_candidates(n=len(scorer._candidates))
    best_c = _select_best_trade_candidate(candidates, day_htf)
    best = dict(bar_idx=best_c[2], score=best_c[0], direction=best_c[1], detail=best_c[3], sub_classifier=sub_clf)
    synth = build_synthetic(best)
    print("===", day, "preflip bar=%s dir=%s score=%.3f tr=%.3f" % (best_c[2], best_c[1], best_c[0], best_c[4]))
    if synth:
        print("   SYNTHETIC same-bar opposite: dir=%s tr=%.3f score=%.3f bar=%s" % (
            synth[2], synth[0], synth[1], synth[3]))
        sd = synth[4]
        print("   synth det: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f exp_l=%.2f exp_s=%.2f" % (
            sd.get("rejection_long", 0), sd.get("rejection_short", 0),
            sd.get("acceptance_long", 0), sd.get("acceptance_short", 0),
            sd.get("expansion_long", 0), sd.get("expansion_short", 0)))
