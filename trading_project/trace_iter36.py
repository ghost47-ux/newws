#!/usr/bin/env python3
"""ITER_36 debug: trace selection + exhaustion override per loss day."""
import pandas as pd
from trading_engine.backtest import prepare_data, DCFG, OPTY
from trading_engine.opportunity import select_daily_trade, _check_exhaustion_override
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine import opportunity as opp

df, htf_series = prepare_data("2024-07-21", "2024-10-16")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_dt"] = pd.to_datetime(df["datetime"])
df["_date"] = df["_dt"].dt.date

orig = opp._check_exhaustion_override

def traced(best, candidates, htf):
    res = orig(best, candidates, htf)
    det = best.get("detail", {})
    print("  OVERRIDE: dir=%s bar=%s score=%.3f rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f htf=%.3f struct=%s sub=%s cond=%s -> exhausted=%s opp=%s" % (
        best.get("direction"), best.get("bar_idx"), best.get("score", 0.0),
        det.get("rejection_long", 0.0), det.get("rejection_short", 0.0),
        det.get("acceptance_long", 0.0), det.get("acceptance_short", 0.0),
        htf, det.get("struct_label"), det.get("sub_classifier"),
        best.get("_exhaustion_cond"), res[0],
        "None" if res[1] is None else "(%s bar=%s tr=%.3f)" % (res[1][2], res[1][3], res[1][0])))
    return res

for day_str in ["2024-10-08", "2024-10-14", "2024-10-04", "2024-10-05", "2024-09-24"]:
    mask = df["_date"] == pd.Timestamp(day_str).date()
    idxs = [i for i in df.index[mask]]
    close_utc = DCFG["session_close_utc"]
    open_utc = OPTY.get("session_open_utc", 6)
    session_idxs = [i for i in idxs if open_utc <= df["_dt"].iloc[i].hour < close_utc]
    if not session_idxs:
        session_idxs = idxs
    day_records = []
    for i in session_idxs:
        day_records.append(dict(
            bar_idx=i, bar_time=df["datetime"].iloc[i],
            main_regime=str(df["main_regime"].iloc[i]),
            sub_classifier=str(df["sub_classifier"].iloc[i]),
            regime_score=float(df["regime_score"].iloc[i]) if "regime_score" in df.columns else 0.0,
            session_label=str(df["session_label"].iloc[i]) if "session_label" in df.columns else "default"))
    sub_clfs = [r["sub_classifier"] for r in day_records]
    main_regs = [r["main_regime"] for r in day_records]
    sub_clf = pd.Series(sub_clfs).mode().iloc[0]
    main_reg = pd.Series(main_regs).mode().iloc[0]
    day_htf = float(htf_series.iloc[session_idxs].median())
    scorer = DynamicOpportunityScorer(df, sub_classifier=sub_clf, htf_slope_pct=day_htf, main_regime=main_reg)
    for r in day_records:
        scorer.update(r["bar_idx"])

    print("")
    print("===== %s day_htf=%.3f sub=%s main=%s =====" % (day_str, day_htf, sub_clf, main_reg))
    opp._check_exhaustion_override = traced
    trade = select_daily_trade(day_records=day_records, df=df, htf_slope_pct=day_htf)
    if trade:
        print("  SELECTED: %s bar=%s entry=%.2f sl=%.2f tp=%.2f flip=%s det=%s tr=%.3f" % (
            trade["direction"], trade["bar_idx"], trade["entry_price"],
            trade["stop_loss"], trade["take_profit"],
            trade.get("exhaustion_flipped"), trade.get("_exhaustion_cond", "?"),
            trade.get("tradeability", 0.0)))
    else:
        print("  SELECTED: None")
