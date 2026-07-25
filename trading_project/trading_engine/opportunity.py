"""
opportunity.py — Daily Opportunity Selector.

Scans the full session, scores every bar, selects the BEST setup.

Selection philosophy:
  - Rank all session bars by their opportunity score
  - The best score wins, but validate multi-bar coherence
  - Fall back gracefully: even a noisy day has a "best available" trade
  - Never miss a day (always select one trade per session)

Output includes:
  - Best bar index, direction, score
  - Setup tier (A/B/C/Fallback)
  - Narrative context (what story justifies this trade)
  - Risk quality score (for position sizing)
"""

import numpy as np
import pandas as pd
from collections import Counter
from typing import Optional

from .config import OPPORTUNITY as CFG, SCORING as SCFG, DECISION as DCFG
from .scoring import DynamicOpportunityScorer
from . import utils as U


def _select_best_trade_candidate(candidates: list, htf_slope_pct: float = 0.5):
    """Pick the best trade candidate by tradeability, not by raw score alone."""
    ranked = []
    for score, direction, idx, detail in candidates:
        tradeability = _tradeability_score(score, detail, direction, htf_slope_pct)
        ranked.append((tradeability, score, direction, idx, detail))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not ranked:
        return None
    tradeability, score, direction, idx, detail = ranked[0]
    return score, direction, idx, detail, tradeability


def _tradeability_score(score: float, detail: dict, direction: str, htf_slope_pct: float) -> float:
    """Rank how tradeable a setup is without blocking it; higher is better."""
    if direction == "LONG":
        structure = float(detail.get("structure_long", 0.0))
        penalty = float(detail.get("long_penalty", 1.0))
        rejection = float(detail.get("rejection_long", 0.0))
        acceptance = float(detail.get("acceptance_long", 0.0))
        opposing_acceptance = float(detail.get("acceptance_short", 0.0))
        momentum = float(detail.get("momentum_long", 0.0))
        opp_penalty = float(detail.get("short_penalty", 1.0))
        struct_label = str(detail.get("struct_label", "")).upper()
    else:
        structure = float(detail.get("structure_short", 0.0))
        penalty = float(detail.get("short_penalty", 1.0))
        rejection = float(detail.get("rejection_short", 0.0))
        acceptance = float(detail.get("acceptance_short", 0.0))
        opposing_acceptance = float(detail.get("acceptance_long", 0.0))
        momentum = float(detail.get("momentum_short", 0.0))
        opp_penalty = float(detail.get("long_penalty", 1.0))
        struct_label = str(detail.get("struct_label", "")).upper()

    quality = score
    quality += 0.18 * structure
    quality += 0.08 * penalty
    quality += 0.07 * rejection
    # A rejection identifies a possible turn; acceptance and momentum prove
    # that the turn is holding.  Ranking the latter explicitly prevents the
    # selector from repeatedly choosing the first wick of a failed reversal.
    quality += 0.10 * acceptance
    quality += 0.05 * momentum
    quality -= 0.04 * max(0.0, 1.0 - opp_penalty)

    if struct_label in {"WEAK_STRUCTURE", "MIXED_STRUCTURE"}:
        quality -= 0.12 * max(0.0, 0.35 - structure)
        if acceptance < 0.45:
            quality -= 0.14 * (0.45 - acceptance)
        if acceptance < opposing_acceptance:
            quality -= 0.08 * (opposing_acceptance - acceptance)

    if direction == "LONG" and htf_slope_pct < 0.30:
        quality -= 0.08
    elif direction == "SHORT" and htf_slope_pct > 0.70:
        quality -= 0.08

    if penalty < 0.45 and structure < 0.25:
        quality -= 0.12
    if rejection < 0.25 and structure < 0.25:
        quality -= 0.10

    return float(np.clip(quality, 0.0, 1.0))


def select_daily_trade(
    day_records: list,
    df: pd.DataFrame,
    htf_slope_pct: float = 0.5,
) -> Optional[dict]:
    """
    Score every session bar. Return the best-scoring bar as the day's trade.

    ALWAYS returns a trade for a valid session.
    Score → size (continuous, no hard blocks).
    Regime adjusts weights inside the scorer — never blocks.

    Args:
        day_records: list of dicts, one per session bar
            (bar_idx, bar_time, main_regime, sub_classifier, ...)
        df: full DataFrame with all perception + regime features
        htf_slope_pct: 0-1 HTF slope percentile (0=strong down, 1=strong up)

    Returns:
        dict with trade parameters, or None if day_records is empty
    """
    if not day_records:
        return None

    # ── Filter warmup and dead-zone bars ─────────────────────────────────────
    session_records = [r for r in day_records
                       if r.get("main_regime", "") != "WARMUP"
                       and r.get("session_label", "") != "dead_zone"]
    if not session_records:
        session_records = day_records  # Use all if filtering left nothing

    # Need minimum bars before making a selection
    min_bars = CFG.get("min_bars_before_selection", 8)
    if len(session_records) < min_bars:
        # Still run but skip the first min_bars/2 bars
        pass

    # ── Determine dominant regime (majority vote over session) ────────────────
    sub_clfs  = [r.get("sub_classifier", "BALANCED_ROTATION") for r in session_records]
    main_regs = [r.get("main_regime",    "RANGING")           for r in session_records]
    sub_clf   = Counter(sub_clfs).most_common(1)[0][0]
    main_reg  = Counter(main_regs).most_common(1)[0][0]

    # ── ITER_04: TRENDING-in-RANGING correction ───────────────────────────────
    # If the sub_classifier majority is TRENDING but the main_regime majority is
    # RANGING, trust the main_regime over sub_clf. What happened: some bars in the
    # session triggered the trend condition (high slope, expanding BB) and got
    # sub_clf=TRENDING with main_regime=TRENDING_UP/DOWN, but they were a minority —
    # the session overall is ranging (RANGING bars are more numerous).
    # Using TRENDING weights on a RANGING session gives 2.2× structure + 1.8× rejection
    # boosts for setups that the market structure does not support.
    # Fix: fall back to BALANCED_ROTATION weights, which treat the session neutrally
    # and let structure/liquidity score the actual opportunity without the trend boost.
    if sub_clf == "TRENDING" and main_reg == "RANGING":
        sub_clf = "BALANCED_ROTATION"

    # ── Run DynamicOpportunityScorer across all session bars ──────────────────
    # ITER_03: pass session-level main_regime so the contra-trend penalty uses
    # a stable session-wide direction (e.g. "TRENDING_DOWN") rather than the
    # bar-level regime_dir which flips on individual 15M bars within the session.
    scorer = DynamicOpportunityScorer(df, sub_classifier=sub_clf,
                                      htf_slope_pct=htf_slope_pct,
                                      main_regime=main_reg)

    skip_warmup = min(min_bars // 2, len(session_records) - 1)
    for k, r in enumerate(session_records):
        if k < skip_warmup:
            continue
        scorer.update(r["bar_idx"])

    best = scorer.get_best()

    if best is not None:
        detail = best.get("detail", {})
        best["tradeability"] = _tradeability_score(
            best.get("score", 0.0), detail, best.get("direction", "LONG"), htf_slope_pct
        )

    # Prefer the most tradeable bar in the session, not merely the highest raw score.
    candidates = scorer.get_top_candidates(n=len(scorer._candidates))
    best_candidate = _select_best_trade_candidate(candidates, htf_slope_pct)
    if best_candidate is not None:
        score, direction, idx, detail, tradeability = best_candidate
        best = dict(
            bar_idx=idx,
            score=score,
            direction=direction,
            sub_classifier=sub_clf,
            detail=detail,
            tradeability=tradeability,
        )

    # ── Absolute fallback ─────────────────────────────────────────────────────
    if best is None:
        last = session_records[-1]
        best = dict(
            bar_idx        = last["bar_idx"],
            score          = 0.05,
            direction      = "LONG",
            sub_classifier = sub_clf,
            detail         = {},
            tradeability   = 0.05,
        )

    # ── Build full trade dict ─────────────────────────────────────────────────
    i         = best["bar_idx"]
    direction = best["direction"]
    score     = best["score"]
    detail    = best.get("detail", {})

    # Score → size and tier
    size, tier = _score_to_size_tier(score)

    # Thresholds from config
    thresholds = CFG
    t_b    = thresholds.get("tier_b_threshold", 0.55)
    forced = score < t_b
    degen  = score < 0.20

    entry_price = float(df["close"].iloc[i])
    atr         = U.safe_get(df, "atr", i, 1.0)
    if atr <= 0:
        atr = 1.0

    # Infer structural zone for SL
    zone = _infer_zone(df, i, direction, atr)

    # Compute SL and TP
    sl, tp, used_struct_tp = _compute_sl_tp(df, i, direction, entry_price, zone, atr)

    # Narrative labels
    scenario = _scenario_label(score)

    # Bar time
    bar_time = df["datetime"].iloc[i] if "datetime" in df.columns else None

    # Score detail for attribution (mapped to legacy names for report compatibility)
    structure_score  = detail.get("structure_long",  0.0) * 100.0 if direction == "LONG" \
                       else detail.get("structure_short", 0.0) * 100.0
    character_score  = detail.get("momentum_long",   0.0) * 100.0 if direction == "LONG" \
                       else detail.get("momentum_short", 0.0) * 100.0
    location_score   = detail.get("imbalance_long",  0.0) * 100.0 if direction == "LONG" \
                       else detail.get("imbalance_short", 0.0) * 100.0
    liquidity_score  = detail.get("liquidity_long",  0.0) * 100.0 if direction == "LONG" \
                       else detail.get("liquidity_short", 0.0) * 100.0
    exhaustion_score = detail.get("exhaustion_long", 0.0) * 100.0 if direction == "LONG" \
                       else detail.get("exhaustion_short", 0.0) * 100.0

    return dict(
        bar_idx               = i,
        bar_time              = bar_time,
        direction             = direction,
        entry_price           = entry_price,
        stop_loss             = sl,
        take_profit           = tp,
        position_size         = size,
        composite             = score * 100.0,
        abs_composite         = score * 100.0,
        opportunity_score     = score,
        setup_tier            = tier,
        setup_scenario        = scenario,
        forced_low_confidence = forced,
        degenerate_forced     = degen,
        used_structural_tp    = used_struct_tp,
        setup_state           = "SCORED",
        setup_quality         = int(round(score * 6)),
        zone_type             = detail.get("sweep_type", sub_clf),
        sweep_type            = detail.get("sweep_type", "NONE"),
        sweep_reclaim         = detail.get("sweep_reclaim", False),
        main_regime           = main_reg,
        sub_classifier        = sub_clf,
        regime_score          = score,
        session_label         = session_records[-1].get("session_label", ""),
        # Behavior engine scores
        rejection_long        = detail.get("rejection_long",  0.0),
        rejection_short       = detail.get("rejection_short", 0.0),
        rejection_label       = detail.get("rejection_label", ""),
        acceptance_long       = detail.get("acceptance_long", 0.0),
        momentum_label        = detail.get("momentum_label",  ""),
        exhaustion_label      = detail.get("exhaustion_label",""),
        compression_label     = detail.get("compression_label",""),
        expansion_label       = detail.get("expansion_label", ""),
        struct_label          = detail.get("struct_label",    ""),
        # Legacy attribution names
        structure_score       = structure_score,
        character_score       = character_score,
        location_score        = location_score,
        liquidity_score       = liquidity_score,
        exhaustion_score      = exhaustion_score,
        # Penalties / narrative
        long_penalty          = detail.get("long_penalty",    1.0),
        short_penalty         = detail.get("short_penalty",   1.0),
        narrative_mult        = detail.get("narrative_mult",  1.0),
        htf_slope             = htf_slope_pct,
        scorer_sub_clf        = sub_clf,
    )


# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def _score_to_size_tier(score: float) -> tuple:
    """Map score → (position_size, tier_label)."""
    t_a = CFG.get("tier_a_threshold", 0.70)
    t_b = CFG.get("tier_b_threshold", 0.55)
    t_c = CFG.get("tier_c_threshold", 0.40)

    if score >= t_a:
        return CFG.get("size_tier_a", 2.00), "A"
    elif score >= t_b:
        return CFG.get("size_tier_b", 1.25), "B"
    elif score >= t_c:
        return CFG.get("size_tier_c", 0.75), "C"
    else:
        return CFG.get("size_minimum", 0.50), "C"


def _scenario_label(score: float) -> str:
    t_a = CFG.get("tier_a_threshold", 0.70)
    t_b = CFG.get("tier_b_threshold", 0.55)
    t_c = CFG.get("tier_c_threshold", 0.40)
    if score >= t_a:
        return "HIGH_CONVICTION"
    elif score >= t_b:
        return "MODERATE_CONV"
    elif score >= t_c:
        return "LOW_CONVICTION"
    else:
        return "MIN_FORCED"


def _infer_zone(df: pd.DataFrame, i: int, direction: str, atr: float) -> dict:
    """Infer structural zone for SL placement from nearby structural levels."""
    zone = {"zone_top": None, "zone_bot": None}

    if direction == "LONG":
        sl_val = U.safe_get(df, "strong_low", i, None)
        pdl    = U.safe_get(df, "pdl",        i, None)
        fvg_bot= U.safe_get(df, "fvg_bull_bot", i, None)
        # Pick best level: structural low > PDL > FVG bottom
        level = None
        for candidate in [sl_val, fvg_bot, pdl]:
            if candidate and not pd.isna(candidate):
                level = float(candidate)
                break
        if level is not None:
            zone["zone_bot"] = level
            zone["zone_top"] = level + atr * 0.5
    else:
        sh_val = U.safe_get(df, "strong_high", i, None)
        pdh    = U.safe_get(df, "pdh",         i, None)
        fvg_top= U.safe_get(df, "fvg_bear_top", i, None)
        level  = None
        for candidate in [sh_val, fvg_top, pdh]:
            if candidate and not pd.isna(candidate):
                level = float(candidate)
                break
        if level is not None:
            zone["zone_top"] = level
            zone["zone_bot"] = level - atr * 0.5

    return zone


def _compute_sl_tp(df, i, direction, entry_price, zone, atr):
    """
    Compute stop-loss and take-profit.
    Uses structural levels when available, ATR fallback otherwise.
    """
    sl_mult = DCFG.get("sl_atr_mult",      1.5)
    sl_buf  = DCFG.get("sl_structure_buffer", 0.25)
    tp_rr   = DCFG.get("tp_rr_fallback",   3.0)
    tp_minrr= DCFG.get("tp_min_rr",        2.5)
    tp_lb   = DCFG.get("tp_structure_lookback", 100)

    # ── Stop Loss ──────────────────────────────────────────────────────────────
    if direction == "LONG":
        if zone.get("zone_bot") is not None:
            sl = float(zone["zone_bot"]) - atr * sl_buf
        else:
            sl_col = df.get("swing_low_level") if hasattr(df, "get") else None
            if sl_col is not None:
                recent = sl_col.iloc[max(0, i - 20): i].dropna()
                if not recent.empty:
                    sl = float(recent.iloc[-1]) - atr * sl_buf
                else:
                    sl = entry_price - atr * sl_mult
            else:
                sl = entry_price - atr * sl_mult
        stop_dist = entry_price - sl
    else:
        if zone.get("zone_top") is not None:
            sl = float(zone["zone_top"]) + atr * sl_buf
        else:
            sh_col = df.get("swing_high_level") if hasattr(df, "get") else None
            if sh_col is not None:
                recent = sh_col.iloc[max(0, i - 20): i].dropna()
                if not recent.empty:
                    sl = float(recent.iloc[-1]) + atr * sl_buf
                else:
                    sl = entry_price + atr * sl_mult
            else:
                sl = entry_price + atr * sl_mult
        stop_dist = sl - entry_price

    sl_min = DCFG.get("sl_min_dist_atr", 0.5) * atr
    stop_dist = max(stop_dist, sl_min)
    if direction == "LONG":
        sl = entry_price - stop_dist
    else:
        sl = entry_price + stop_dist

    # ── Take Profit ────────────────────────────────────────────────────────────
    min_tp_dist       = stop_dist * tp_minrr
    used_structural   = False
    window            = df.iloc[max(0, i - tp_lb): i]

    if direction == "LONG":
        candidates = window["swing_high_level"].dropna() if "swing_high_level" in window.columns \
                     else pd.Series(dtype=float)
        candidates = candidates[candidates > entry_price + min_tp_dist]
        if not candidates.empty:
            tp = float(candidates.min())
            used_structural = True
        else:
            sh = U.safe_get(df, "strong_high", i, None)
            if sh and not pd.isna(sh) and float(sh) > entry_price + min_tp_dist:
                tp = float(sh); used_structural = True
            else:
                tp = entry_price + stop_dist * tp_rr
    else:
        candidates = window["swing_low_level"].dropna() if "swing_low_level" in window.columns \
                     else pd.Series(dtype=float)
        candidates = candidates[candidates < entry_price - min_tp_dist]
        if not candidates.empty:
            tp = float(candidates.max())
            used_structural = True
        else:
            sl_level = U.safe_get(df, "strong_low", i, None)
            if sl_level and not pd.isna(sl_level) and float(sl_level) < entry_price - min_tp_dist:
                tp = float(sl_level); used_structural = True
            else:
                tp = entry_price - stop_dist * tp_rr

    return sl, tp, used_structural
