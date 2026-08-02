#!/usr/bin/env python3
"""Simulate Fix B (09-11) and Fix C (09-18) flip targets end-to-end."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

from trading_engine.backtest import prepare_data
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.opportunity import _tradeability_score, _select_best_trade_candidate
from trading_engine.execution import ExecutionPlanner, ExecutionBacktester

df, htf = prepare_data("2024-07-20", "2024-09-18")
if "datetime" not in df.columns:
    df = df.reset_index()
df["_dt"] = pd.to_datetime(df["datetime"])
df["_date"] = df["_dt"].dt.date

planner = ExecutionPlanner()
backtester = ExecutionBacktester()

def run_trade(direction, bar_idx, htf_day, sub="COMPRESSION_SQUEEZE", reg="RANGING"):
    """Build a trade dict at bar_idx in direction and simulate it."""
    i = int(bar_idx)
    entry = float(df["close"].iloc[i])
    atr = float(df["atr"].iloc[i]) if "atr" in df.columns else 1.0
    if atr <= 0: atr = 1.0
    trade = dict(
        bar_idx=i, direction=direction, entry_price=entry,
        stop_loss=0.0, take_profit=0.0, position_size=1.0,
        sub_classifier=sub, main_regime=reg, htf_slope=htf_day,
        timing=0.5, setup_tier="B",
        sweep_reclaim=False, sweep_type="NONE",
        rejection_long=0.5, rejection_short=0.5,
        acceptance_long=0.5, acceptance_short=0.5,
        momentum_label="", expansion_label="", struct_label="",
        exhaustion_long=0.3, exhaustion_short=0.3,
        exhaustion_flipped=True,  # flipped trades get MARKET/LIMIT handling
    )
    # Need proper SL/TP - reuse opportunity's compute
    from trading_engine.opportunity import _compute_sl_tp, _infer_zone
    zone = _infer_zone(df, i, direction, atr)
    sl, tp, _ = _compute_sl_tp(df, i, direction, entry, zone, atr,
                               sub_clf=sub, htf_slope_pct=htf_day, main_regime=reg)
    trade["stop_loss"] = sl
    trade["take_profit"] = tp
    plan = planner.plan(trade, df)
    sim = backtester.simulate(trade, plan, df)
    return sim, plan

def build_synthetic(detail, direction, score, htf_day):
    """Mirror of opportunity.py's synthetic-opposite construction."""
    opp_detail = dict(detail)
    for pair in [("rejection_long", "rejection_short"), ("expansion_long", "expansion_short"),
                 ("acceptance_long", "acceptance_short"), ("structure_long", "structure_short"),
                 ("momentum_long", "momentum_short"), ("exhaustion_long", "exhaustion_short"),
                 ("imbalance_long", "imbalance_short"), ("liquidity_long", "liquidity_short"),
                 ("long_penalty", "short_penalty")]:
        k_l, k_s = pair
        opp_detail[k_l], opp_detail[k_s] = float(opp_detail.get(k_s, 0.5)), float(opp_detail.get(k_l, 0.5))
    opp_dir = "LONG" if direction == "SHORT" else "SHORT"
    adj = score * 0.85
    tr = _tradeability_score(adj, opp_detail, opp_dir, htf_day)
    return tr, adj, opp_dir

# ═══ Fix B: 09-11 far flip vs same-bar synthetic ═══
print("=== FIX B: 09-11 ===")
mask = df["_date"] == pd.Timestamp("2024-09-11").date()
day = df[mask]
session = day[(day["_dt"].dt.hour >= 6) & (day["_dt"].dt.hour < 20)]
day_htf = float(htf.iloc[session.index].median())
scorer = DynamicOpportunityScorer(df, sub_classifier="COMPRESSION_SQUEEZE",
                                  htf_slope_pct=day_htf, main_regime="RANGING")
for i in session.index:
    scorer.update(i)
cands = scorer.get_top_candidates(n=len(scorer._candidates))

# exhausted bar = pre-flip SHORT at 10:45 (exp_s=0.99 capitulation)
ex_i = None
for c in cands:
    sl, ss, det = scorer._score_bar(c[2])
    if det.get("expansion_short", 0) > 0.95:
        ex_i = c[2]; break
# far target = LONG best opposite
longs = [c for c in cands if c[1] == "LONG"]
far_best = _select_best_trade_candidate(longs, day_htf)
print(f"exhausted bar (SHORT capitulation): {ex_i} {str(df['datetime'].iloc[ex_i])[11:16]}")
print(f"far flip target LONG: bar {far_best[2]} {str(df['datetime'].iloc[far_best[2]])[11:16]} tr={far_best[4]:.3f}")

# same-bar synthetic at exhausted bar
for c in cands:
    if c[2] == ex_i:
        sl, ss, det = scorer._score_bar(ex_i)
        syn_tr, syn_sc, syn_dir = build_synthetic(det, "SHORT", ss, day_htf)
        print(f"same-bar synthetic at {ex_i}: dir={syn_dir} score={syn_sc:.3f} tr={syn_tr:.3f}")
        sim_far, _ = run_trade("LONG", far_best[2], day_htf)
        sim_syn, _ = run_trade(syn_dir, ex_i, day_htf)
        print(f"  FAR flip   -> {sim_far.get('exec_type')} {sim_far.get('outcome')} pnl={sim_far.get('pnl',0):.2f}")
        print(f"  SYNTHETIC  -> {sim_syn.get('exec_type')} {sim_syn.get('outcome')} pnl={sim_syn.get('pnl',0):.2f}")
        break

# ═══ Fix C: 09-18 SSL_PDL sweep+reclaim in UPTREND ═══
print("\n=== FIX C: 09-18 ===")
mask = df["_date"] == pd.Timestamp("2024-09-18").date()
day = df[mask]
session = day[(day["_dt"].dt.hour >= 6) & (day["_dt"].dt.hour < 20)]
day_htf = float(htf.iloc[session.index].median())
scorer = DynamicOpportunityScorer(df, sub_classifier="COMPRESSION_SQUEEZE",
                                  htf_slope_pct=day_htf, main_regime="RANGING")
for i in session.index:
    scorer.update(i)
cands = scorer.get_top_candidates(n=len(scorer._candidates))

# selected SHORT = bar 3909 (14:45, SSL_PDL sweep, tr highest among SHORT)
shorts = [c for c in cands if c[1] == "SHORT"]
sel = _select_best_trade_candidate(shorts, day_htf)
sel_i = sel[2]
print(f"selected SHORT: bar {sel_i} {str(df['datetime'].iloc[sel_i])[11:16]} tr={sel[4]:.3f}")
sl0, ss0, det0 = scorer._score_bar(sel_i)
print(f"  struct={det0.get('struct_label')} sweep={det0.get('sweep_type')} reclaim={det0.get('sweep_reclaim')} "
      f"liq_l={det0.get('liquidity_long',0):.2f} liq_s={det0.get('liquidity_short',0):.2f}")

# best opposite LONG candidate (ranked_opposite path)
longs = [c for c in cands if c[1] == "LONG"]
opp_best = _select_best_trade_candidate(longs, day_htf)
print(f"best opposite LONG: bar {opp_best[2]} {str(df['datetime'].iloc[opp_best[2]])[11:16]} tr={opp_best[4]:.3f}")

# same-bar synthetic at the sweep bar
syn_tr, syn_sc, syn_dir = build_synthetic(det0, "SHORT", ss0, day_htf)
print(f"same-bar synthetic at {sel_i}: dir={syn_dir} score={syn_sc:.3f} tr={syn_tr:.3f}")

sim_opp, _ = run_trade("LONG", opp_best[2], day_htf)
sim_syn2, _ = run_trade(syn_dir, sel_i, day_htf)
print(f"  OPPOSITE-cand flip (LONG@{opp_best[2]}) -> {sim_opp.get('exec_type')} {sim_opp.get('outcome')} pnl={sim_opp.get('pnl',0):.2f}")
print(f"  SAME-BAR synth ({syn_dir}@{sel_i}) -> {sim_syn2.get('exec_type')} {sim_syn2.get('outcome')} pnl={sim_syn2.get('pnl',0):.2f}")

# also verify Fix A: 08-26 with lookback - what trade does the bot now pick?
print("\n=== FIX A: 08-26 with lookback ===")
mask = df["_date"] == pd.Timestamp("2024-08-26").date()
day = df[mask]
session = day[(day["_dt"].dt.hour >= 6) & (day["_dt"].dt.hour < 20)]
day_htf = float(htf.iloc[session.index].median())
from trading_engine.opportunity import select_daily_trade
day_records = []
for i in session.index:
    day_records.append(dict(
        bar_idx=i, bar_time=df["datetime"].iloc[i],
        main_regime=str(df["main_regime"].iloc[i]),
        sub_classifier=str(df["sub_classifier"].iloc[i]),
        regime_score=float(df["regime_score"].iloc[i]) if "regime_score" in df.columns else 0.0,
        session_label=str(df.get("session_label", pd.Series("default")).iloc[i]) if "session_label" in df.columns else "default",
    ))
trade = select_daily_trade(day_records=day_records, df=df, htf_slope_pct=day_htf)
if trade is None:
    print("  select_daily_trade -> None (no trade)")
else:
    sim_t, plan_t = run_trade(trade["direction"], trade["bar_idx"], day_htf)
    print(f"  trade: {trade['direction']} bar {trade['bar_idx']} {str(df['datetime'].iloc[trade['bar_idx']])[11:16]}")
    print(f"  -> {sim_t.get('exec_type')} {sim_t.get('outcome')} pnl={sim_t.get('pnl',0):.2f}")
