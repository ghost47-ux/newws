"""Compute the same-bar synthetic opposite tradeability inside the REAL override flow."""
import pandas as pd
import trading_engine.opportunity as opp
from trading_engine.backtest import prepare_data, DCFG, OPTY

df, htf_series = prepare_data("2024-08-26", "2024-09-18")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_date"] = pd.to_datetime(df["datetime"]).dt.date
days = sorted(df["_date"].unique())
close_utc = DCFG["session_close_utc"]
open_utc = OPTY.get("session_open_utc", 6)

TARGETS = ("2024-09-02", "2024-09-04", "2024-09-06", "2024-09-11")
_orig = opp._check_exhaustion_override
_log = {}

def patched(best, candidates, htf_slope_pct):
    d = best.get("detail", {})
    bidx = best.get("bar_idx")
    bdir = best.get("direction")
    bscore = best.get("score", 0.0)
    # Build same-bar synthetic exactly like the real code does
    synth = None
    if d and bidx is not None:
        od = dict(d)
        for pair in [("rejection_long", "rejection_short"), ("expansion_long", "expansion_short"),
                     ("acceptance_long", "acceptance_short"), ("structure_long", "structure_short"),
                     ("momentum_long", "momentum_short"), ("exhaustion_long", "exhaustion_short"),
                     ("imbalance_long", "imbalance_short"), ("liquidity_long", "liquidity_short"),
                     ("long_penalty", "short_penalty")]:
            kl, ks = pair
            od[kl], od[ks] = float(od.get(ks, 0.5)), float(od.get(kl, 0.5))
        sdir = "LONG" if bdir == "SHORT" else "SHORT"
        sscore = bscore * 0.85
        str_ = opp._tradeability_score(sscore, od, sdir, htf_slope_pct)
        synth = (str_, sscore, sdir, bidx, od)
    res = _orig(best, candidates, htf_slope_pct)
    exhausted, opp_best = res
    _log["synth"] = synth
    _log["cond"] = best.get("_exhaustion_cond", 0)
    _log["far"] = opp_best if (opp_best is not None and len(opp_best) > 3) else None
    _log["exhausted"] = exhausted
    return res

opp._check_exhaustion_override = patched

for day in days:
    if str(day) not in TARGETS:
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
    day_htf = float(htf_series.iloc[session_idxs].median())
    trade = opp.select_daily_trade(day_records=day_records, df=df, htf_slope_pct=day_htf)
    print("===", day)
    print("   exhausted=%s cond=%s" % (_log.get("exhausted"), _log.get("cond")))
    syn = _log.get("synth")
    if syn:
        print("   SYNTH same-bar: bar=%s dir=%s tr=%.3f score=%.3f" % (syn[3], syn[2], syn[0], syn[1]))
        sd = syn[4]
        print("      det: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f exp_l=%.2f exp_s=%.2f struct=%s" % (
            sd.get("rejection_long", 0), sd.get("rejection_short", 0),
            sd.get("acceptance_long", 0), sd.get("acceptance_short", 0),
            sd.get("expansion_long", 0), sd.get("expansion_short", 0), sd.get("struct_label")))
    far = _log.get("far")
    if far:
        print("   FAR target: bar=%s dir=%s tr=%.3f score=%.3f dist=%d" % (
            far[3], far[2], far[0], far[1], abs(far[3] - (trade or {}).get("bar_idx", 0) or 0)))
    if trade:
        print("   FINAL: bar=%s dir=%s flip=%s" % (
            trade.get("bar_idx"), trade.get("direction"), trade.get("exhaustion_flipped")))
