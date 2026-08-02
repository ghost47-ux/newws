"""Dump top-level sweep/struct/expansion data for every trade via select_daily_trade."""
import pandas as pd
from trading_engine.backtest import prepare_data, DCFG, OPTY
from trading_engine.opportunity import select_daily_trade

df, htf_series = prepare_data("2024-08-26", "2024-09-18")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_date"] = pd.to_datetime(df["datetime"]).dt.date
days = sorted(df["_date"].unique())
close_utc = DCFG["session_close_utc"]
open_utc = OPTY.get("session_open_utc", 6)

for day in days:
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
    trade = select_daily_trade(day_records=day_records, df=df, htf_slope_pct=day_htf)
    if trade is None:
        print(day, "NO TRADE")
        continue
    print("%-10s dir=%-5s bar=%-4d flip=%-5s cond=%-3s htf=%.2f sweep=%-16s reclaim=%-5s struct=%s exp=%s rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f" % (
        str(day), trade.get("direction"), trade.get("bar_idx"),
        trade.get("exhaustion_flipped"), trade.get("_exhaustion_cond", "?"),
        day_htf, str(trade.get("sweep_type", "NONE")), trade.get("sweep_reclaim", False),
        trade.get("struct_label", ""), trade.get("expansion_label", ""),
        trade.get("rejection_long", 0), trade.get("rejection_short", 0),
        trade.get("acceptance_long", 0), trade.get("acceptance_short", 0)))
