"""Instrument exhaustion override flips: pre-flip selection, condition, target distance."""
import pandas as pd
from trading_engine.backtest import prepare_data, DCFG, OPTY
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.opportunity import _check_exhaustion_override, _select_best_trade_candidate

df, htf_series = prepare_data("2024-08-26", "2024-09-18")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_date"] = pd.to_datetime(df["datetime"]).dt.date
days = sorted(df["_date"].unique())
close_utc = DCFG["session_close_utc"]
open_utc = OPTY.get("session_open_utc", 6)

for day in days:
    if str(day) not in ("2024-09-02", "2024-09-04", "2024-09-06", "2024-09-11"):
        continue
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
    # best_c = (score, direction, idx, detail, tradeability)
    print("===", day, "preflip: bar=%s dir=%s score=%.3f tr=%.3f" % (
        best_c[2], best_c[1], best_c[0], best_c[4]))
    bd = best_c[3]
    print("   preflip det: exp_l=%.2f exp_s=%.2f rej_l=%.2f rej_s=%.2f struct=%s sub=%s" % (
        bd.get("expansion_long", 0), bd.get("expansion_short", 0),
        bd.get("rejection_long", 0), bd.get("rejection_short", 0),
        bd.get("struct_label"), bd.get("sub_classifier")))
    exhausted, opp = _check_exhaustion_override(dict(
        bar_idx=best_c[2], score=best_c[0], direction=best_c[1], detail=best_c[3],
        sub_classifier=sub_clf), candidates, day_htf)
    print("   exhausted=%s cond=%s" % (exhausted, best_c[3].get("_exhaustion_cond") or "?"))
    if opp is not None and len(opp) > 3:
        print("   flip target: bar=%s dir=%s tr=%.3f score=%.3f | dist=%d bars" % (
            opp[3], opp[2], opp[0], opp[1], abs(opp[3] - best_c[2])))
        od = opp[4]
        print("   flip det: exp_l=%.2f exp_s=%.2f acc_l=%.2f acc_s=%.2f rej_l=%.2f rej_s=%.2f struct=%s htf=%.2f" % (
            od.get("expansion_long", 0), od.get("expansion_short", 0),
            od.get("acceptance_long", 0), od.get("acceptance_short", 0),
            od.get("rejection_long", 0), od.get("rejection_short", 0),
            od.get("struct_label"), day_htf))
