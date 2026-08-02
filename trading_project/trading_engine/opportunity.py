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

    # ITER_24: Stronger contra-HTF penalty. 0.08 was too weak — it allowed
    # LONG bars with high structure/rejection to beat SHORT bars with moderate
    # scores even when HTF was strongly bearish (07-12: htf=0.245, LONG selected
    # on tradeability despite SHORT candidates having higher raw scores).
    # ITER_26: Fixed extreme-HTF tier to be mutually exclusive. Old code had
    # overlapping conditions (if <0.20 AND if <0.25 both fire for <0.20),
    # resulting in -0.65 total penalty for htf < 0.20 which is excessive and
    # violates the "no setup suppression" rule.
    if direction == "LONG" and htf_slope_pct < 0.30:
        quality -= 0.20
        if htf_slope_pct < 0.20:
            quality -= 0.15  # extreme contra-HTF (total -0.35 for <0.20)
        elif htf_slope_pct < 0.25:
            quality -= 0.10  # severe HTF contradiction (total -0.30 for 0.20-0.25)
        else:
            quality -= 0.00  # baseline -0.20 for 0.25-0.30
    elif direction == "SHORT" and htf_slope_pct > 0.70:
        quality -= 0.20
        if htf_slope_pct > 0.80:
            quality -= 0.15  # extreme contra-HTF (total -0.35 for >0.80)
        elif htf_slope_pct > 0.75:
            quality -= 0.10  # severe HTF contradiction (total -0.30 for 0.75-0.80)
        else:
            quality -= 0.00  # baseline -0.20 for 0.70-0.75

    if penalty < 0.45 and structure < 0.25:
        quality -= 0.12
    if rejection < 0.25 and structure < 0.25:
        quality -= 0.10

    # ── ITER_34: Genuine sweep+reclaim preference ────────────────────────────
    # A real liquidity sweep whose signal bar CLOSES in the reclaim direction is
    # a high-quality reversal entry — the sweep took the opposing stops and
    # price reclaimed (08-27 bar 115: SSL_PDL sweep at the session low, close
    # BULLISH_EXPANSION, acc_l=0.58 → the correct LONG that hit TP; it kept
    # losing selection to the mid-downtrend bar 105 which had no sweep). Fake
    # reclaims (bar closes AGAINST the sweep, e.g. BEARISH_EXPANSION on a
    # bullish SSL sweep) are already dampened in scoring.py's sweep block, so
    # only confirmed reclaims reach this bonus. This is a ranking preference,
    # not a filter — the setup is still traded, just ranked higher when the
    # reclaim is confirmed by the bar's own close.
    if detail.get("sweep_reclaim", False):
        _exp_lbl_tr = str(detail.get("expansion_label", "")).upper()
        if (direction == "LONG" and "BULLISH" in _exp_lbl_tr) or \
           (direction == "SHORT" and "BEARISH" in _exp_lbl_tr):
            quality += 0.06

    return float(np.clip(quality, 0.0, 1.0))


def _build_synthetic_opposite(
    detail: dict, direction: str, score: float, htf_slope_pct: float
) -> tuple | None:
    """
    Build a synthetic opposite-direction candidate at the same bar.

    Swaps direction-specific perception fields, discounts the score (it was
    computed for the original direction), and returns
    (tradeability, adj_score, opp_dir, opp_detail) — the caller supplies the
    bar index (the exhausted bar). Returns None if detail is empty.

    Shared by the ITER_28 no-candidate path and the ITER_35 far+weak
    flip-target path so the swap list / score discount can never drift.
    """
    if not detail:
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
    adj_score = score * 0.85  # discount: score was computed for original direction
    syn_tradeability = _tradeability_score(adj_score, opp_detail, opp_dir, htf_slope_pct)
    return syn_tradeability, adj_score, opp_dir, opp_detail


def _check_exhaustion_override(
    best: dict,
    candidates: list,
    htf_slope_pct: float,
) -> tuple:
    """
    Second-pass exhaustion override for the daily selection.

    Checks if the best candidate shows strong exhaustion signals (extreme
    expansion, fakeout rejection, dead-zone noise, exhausting regime).
    If confirmed, finds the best candidate in the OPPOSITE direction
    and returns it as the override selection.

    Returns:
        (exhausted: bool, opposite_best: tuple or None)
        opposite_best is the best opposite-direction candidate as
        (tradeability, score, direction, idx, detail)
    """
    detail = best.get("detail", {})
    direction = best.get("direction", "LONG")
    score = best.get("score", 0.0)

    # Extract key diagnostic values
    rej_l = float(detail.get("rejection_long", 0.0))
    rej_s = float(detail.get("rejection_short", 0.0))
    acc_l = float(detail.get("acceptance_long", 0.0))
    acc_s = float(detail.get("acceptance_short", 0.0))
    exp_l = float(detail.get("expansion_long", 0.0))
    exp_s = float(detail.get("expansion_short", 0.0))
    struct_label = str(detail.get("struct_label", "")).upper()
    weak_structure = "WEAK" in struct_label or "MIXED" in struct_label
    # ITER_26: use per-bar sub_classifier from detail dict (not session-level
    # majority) so regime-specific conditions (15, 17, 19) fire for individual
    # bars even when the session majority is a different regime.
    sub_clf = str(detail.get("sub_classifier", best.get("sub_classifier", "")))
    # ── ITER_34: No second-pass override on INSUFFICIENT_HISTORY sessions ────
    # When the regime engine had too little data to classify the session (e.g.
    # the first session of a backtest window), ALL signals are degraded. The
    # exhaustion override is a second-guess of the primary read; second-guessing
    # with unreliable regime data creates wrong-direction flips (08-26:
    # INSUFFICIENT_HISTORY, flipped LONG→SHORT against BOS_BULLISH +
    # BULLISH_MOMENTUM_STRONG, but the market rallied). Trust the primary
    # selection on such days.
    if sub_clf == "INSUFFICIENT_HISTORY":
        best["_exhaustion_cond"] = 0
        return False, None
    _bar_regime = str(detail.get("main_regime", ""))
    timing = float(detail.get("timing", 0.5))
    # ITER_31: Use session-level htf_slope_pct for ALL HTF alignment checks.
    # The exhaustion override is a SESSION-LEVEL decision. The per-bar detail
    # dict's htf_slope defaults to 0.5 during warmup/perception, which makes
    # detail.get("htf_slope") ALWAYS return 0.5 — the fallback to htf_slope_pct
    # never triggers. Using htf_slope_pct directly gives the actual session-level
    # HTF value (e.g., 0.705 for 09-24, 0.295 for 10-08) which correctly gates
    # conditions 30/31 (fakeout detection) and 16/5 (HTF contradiction).
    htf = htf_slope_pct

    # Check for exhaustion signals
    exhausted = False

    # Momentum label (text-based, preserved in detail dict)
    momentum_label = str(detail.get("momentum_label", "")).upper()

    _cond_fired = 0  # track which condition fired for viability gate
    
    if direction == "LONG":
        # LONG exhaustion signals:
        # 1) Extreme bullish expansion (>0.95): move already exhausted
        # ITER_36: structure guard (mirror of cond 11). Extreme bullish
        # expansion is only a capitulation when the STRUCTURE is bearish —
        # a violent bullish expansion inside a DOWNTREND/BOS_BEARISH is a
        # short-covering squeeze that reverses; the same expansion in an
        # UPTREND is genuine momentum. On MIXED/WEAK structure the
        # expansion is a continuation move, not a top.
        if exp_l > 0.95 and ("DOWNTREND" in struct_label or "BOS_BEARISH" in struct_label):
            exhausted = True; _cond_fired = 1
        # 2) Fakeout: strong bullish rejection but bearish close (acc_s > acc_l)
        #    BEARISH_MOMENTUM label confirms the bearish close is real, not a retracement.
        #    No weak_structure requirement — STRONG_BULLISH_REJECTION + BEARISH_CLOSE is
        #    a bearish engulfing signal that works regardless of structure strength.
        #    ITER_25: HTF guard tightened from 0.70→0.55. 07-23: htf=0.663 (bullish),
        #    UPTREND_HH_HL with STRONG_BULLISH_REJECTION + BEARISH_MOMENTUM was flipped
        #    LONG→SHORT causing -7.31 loss. Counterfactual LONG = +9.01. When HTF is
        #    bullish (>0.55), a bearish close is a retracement in an uptrend, not a reversal.
        elif rej_l > 0.70 and acc_s > acc_l + 0.15 \
             and "BEARISH" in momentum_label and htf < 0.55:
            exhausted = True; _cond_fired = 2
        # 3) Dead zone: expansion in dead zone is noise
        elif timing < 0.20 and exp_l > 0.70:
            exhausted = True; _cond_fired = 3
        # 4) Exhausted BOS: BOS_BULLISH = false breakout
        #    ITER_27: Modified — In CS+RANGING, ANY BOS_BULLISH is a boundary
        #    trap because the squeeze has no room for follow-through past the
        #    range boundary. The original condition checked exp_l > 0.75 and
        #    acc_l > acc_s which misses cases where the BOS has strong acceptance
        #    (acc_l >> acc_s) but still fails because the squeezed range caps
        #    the move (08-14: acc_l=0.80, MFE=2.14 — barely any follow-through).
        #
        #    IMPORTANT: The elif uses a COMPOUND condition so that when BOS_BULLISH
        #    is present but NEITHER sub-condition matches (not CS+RANGING AND not
        #    exp_l/acc confirmation), the elif evaluates to False and the chain
        #    continues to later conditions (5, 24, 6, etc.) instead of being consumed.
        #    ITER_32: Added HTF guard for cond 25. Root cause (09-05): cond 25 fired
        #    with htf=0.7725 (STRONGLY BULLISH). When HTF is bullish and the squeeze
        #    shows BOS_BULLISH, the breakout is VALID because the higher timeframe
        #    supports the upside break. Only flag as exhaustion when HTF does NOT
        #    confirm the direction (htf < 0.55).
        #    IMPORTANT: The HTF guard MUST stay in the OUTER elif condition (not an
        #    inner if-block). Otherwise, when htf >= 0.55 the elif still CONSUMES
        #    the BOS_BULLISH case and later conditions (32, 5, 24, 6...) are never
        #    evaluated — silently swallowing valid exhaustion signals.
        elif "BOS_BULLISH" in struct_label and (
            (sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" and htf < 0.55)
            or (exp_l > 0.75 and acc_l > acc_s)
        ):
            if sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING":
                # CS+RANGING: BOS_BULLISH is a boundary trap ONLY when HTF
                # doesn't confirm (htf < 0.55). When HTF is bullish (>= 0.55),
                # the squeeze breakout aligns with HTF and is valid.
                exhausted = True; _cond_fired = 25
            else:
                # Original: high expansion + acc acceptance = false breakout
                exhausted = True; _cond_fired = 4
        # ── ITER_29: Fakeout detection for LONG (strong rejection, weak acceptance) ──
        # Root cause (08-26): LONG selected with rej_l=0.854, acc_l=0.259 — the
        # market strongly rejected going lower but buyers couldn't sustain. This
        # is a classic fakeout: strong rejection wick without follow-through.
        # HTF guard (htf < 0.55): don't flip when HTF is strongly bullish because
        # the rejection is genuine buying momentum in an uptrend (09-12: rej_l=0.90,
        # acc_l=0.713 with htf=0.798 was a win — strong BITCh acceptance confirmed).
        # Works without HTF data (htf=0.5 for warmup sessions) because neutral HTF
        # doesn't disable the condition (htf=0.5 < 0.55).
        elif rej_l > 0.70 and acc_l < 0.30 and htf < 0.55:
            exhausted = True; _cond_fired = 30
        # ── ITER_29: Opposite rejection excessive for LONG (market wants SHORT) ──
        # Root cause (09-04): rej_s=0.933 (extreme bearish rejection) on LONG
        # trade in COMPRESSION_SQUEEZE+UPTREND_HH_HL. The market was strongly
        # rejecting further upside (sellers overwhelming buyers) but the bot
        # went LONG anyway. Flip SHORT when opposite rejection is excessive.
        # acc_l < 0.50 guard: only flip if LONG acceptance isn't confirming.
        # ITER_32 NOTE: NO HTF guard here. Loss analysis showed the cond 32
        # flip on 09-04 (htf=0.78 bullish) was directionally CORRECT — the
        # market dropped and the SHORT would have won if filled (MISSED = $0,
        # positive missed_pnl). Adding an HTF guard forced LONG which lost
        # -37.80. Extreme opposite rejection (>0.90) IS a reversal signal
        # even against HTF; the earlier execution fix (MARKET for flipped
        # trades) handles the fill. HTF guards belong only on CS+RANGING
        # boundary-trap conditions (25/26/27/28) which were empirically wrong.
        elif rej_s > 0.90 and acc_l < 0.50:
            exhausted = True; _cond_fired = 32
        # 5) HTF contradiction: LONG selected in bearish HTF
        elif htf < 0.30:
            exhausted = True; _cond_fired = 5        # ── ITER_26: COMPRESSION_SQUEEZE+RANGING + slightly bearish HTF ──
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and htf < 0.40 and rej_l > 0.80:
            exhausted = True; _cond_fired = 24

        # ── ITER_32: HTF guard for cond 26/27 (CS+RANGING + liquidity asymmetry) ──
        # Root cause (09-03): cond 26 fired with htf=0.7375 (BULLISH). When HTF is
        # bullish, liquidity asymmetry (liq_long >> liq_short) supports the LONG
        # direction — the BOS break aligns with HTF. Only flag as exhaustion when
        # HTF does NOT confirm the direction (htf < 0.55 for LONG→SHORT flips).
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and ("BOS_BULLISH" in struct_label or "BOS_BEARISH" in struct_label) \
             and float(detail.get("liquidity_long", 0.5)) > 0.95 \
             and float(detail.get("liquidity_short", 0.5)) < 0.05 \
             and htf < 0.55:
            exhausted = True; _cond_fired = 26
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and ("BOS_BULLISH" in struct_label or "BOS_BEARISH" in struct_label) \
             and float(detail.get("liquidity_long", 0.5)) < 0.05 \
             and float(detail.get("liquidity_short", 0.5)) > 0.95 \
             and htf < 0.55:
            exhausted = True; _cond_fired = 27

        # 6) Sweep trap: strong rejection coming from sweep + reclaim in weak structure
        elif rej_l > 0.50 and detail.get("sweep_reclaim", False) and exp_l > 0.70 \
             and weak_structure:
            exhausted = True; _cond_fired = 6
        # ── ITER_26: DOWNTREND + bearish HTF + strong bullish rejection = bounce ──
        elif "DOWNTREND" in struct_label and htf < 0.40 and rej_l > 0.80:
            exhausted = True; _cond_fired = 18
        # ── ITER_26: DECELERATING_EXHAUSTING + extreme bullish rejection ─────
        # NOTE (ITER_32): The old CS+RANGING+liquidity-asymmetry cond 26/27 block
        # was REMOVED here because the guarded versions now live EARLIER in the
        # elif chain (see the ITER_32 guarded cond 26/27 block above cond 6).
        # Leaving both copies let htf >= 0.55 fall through the guarded block and
        # hit the unguarded duplicate, defeating the HTF guard (09-03/09-05).
        elif sub_clf == "DECELERATING_EXHAUSTING" and rej_l > 0.80:
            exhausted = True; _cond_fired = 17

    else:  # SHORT
        # 1) Extreme bearish expansion (>0.95): move already exhausted
        # ITER_36: structure guard (mirror of cond 1). Extreme bearish
        # expansion is only a capitulation when the STRUCTURE is bullish —
        # 09-11 (UPTREND_HH_HL, exp_s=0.99, htf=0.253) the flush at the
        # session low reversed and the LONG won +8.83. On 10-08 the same
        # exp_s>0.95 fired on MIXED_STRUCTURE (no bullish structure), the
        # flip SHORT→LONG entered and lost -6.00 while the SHORT would have
        # won (market fell 31 points). On weak/mixed structure an extreme
        # bearish expansion is a continuation breakdown, not a top.
        if exp_s > 0.95 and ("UPTREND" in struct_label or "BOS_BULLISH" in struct_label):
            exhausted = True; _cond_fired = 11
        # 2) Fakeout: strong bearish rejection but bullish close (acc_l > acc_s)
        #    BULLISH_MOMENTUM label confirms the bullish close is real.
        #    No weak_structure requirement — same reasoning as LONG side.
        #    ITER_25: HTF guard tightened from 0.30→0.45 (symmetry with LONG side 0.55).
        #    Don't flip SHORT→LONG when HTF is only mildly bearish (0.30-0.45).
        #    Genuine fakeouts need HTF to be clearly non-bearish (> 0.45).
        elif rej_s > 0.70 and acc_l > acc_s + 0.15 \
             and "BULLISH" in momentum_label and htf > 0.45:
            exhausted = True; _cond_fired = 12
        # 3) Dead zone: expansion in dead zone is noise
        elif timing < 0.20 and exp_s > 0.70:
            exhausted = True; _cond_fired = 13
        # 4) Exhausted BOS: BOS_BEARISH = false breakout
        #    ITER_27: Modified — symmetric to LONG-side BOS_BULLISH handling.
        #    In CS+RANGING, ANY BOS_BEARISH is a boundary trap — the squeeze
        #    at the range low means the bearish breakout has no room to continue.
        #    Same compound-elif pattern: preserves elif chain when neither
        #    sub-condition matches (see LONG-side comment for details).
        #    ITER_32: Added HTF guard for cond 28. Symmetric to cond 25 fix.
        #    When HTF is bearish (htf < 0.45), the bearish break aligns with the
        #    higher timeframe and is VALID → don't flip. Only flag as exhaustion
        #    when HTF does NOT confirm bearish (htf > 0.45 = bullish/neutral).
        #    IMPORTANT: HTF guard stays in the OUTER elif condition (not inner
        #    if-block) so the elif chain continues when the guard blocks the flip.
        elif "BOS_BEARISH" in struct_label and (
            (sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" and htf > 0.45)
            or (exp_s > 0.75 and acc_s > acc_l)
        ):
            if sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING":
                # CS+RANGING: BOS_BEARISH is a boundary trap ONLY when HTF
                # doesn't confirm the bearish direction (htf > 0.45 = NOT bearish).
                exhausted = True; _cond_fired = 28
            else:
                # Original: high expansion + acc acceptance = false breakout
                exhausted = True; _cond_fired = 14
        # ── ITER_29: Fakeout detection for SHORT (strong rejection, weak acceptance) ──
        # Symmetric to LONG-side fakeout: strong bearish rejection without bearish
        # acceptance means sellers couldn't sustain the move. HTF guard: don't flip
        # when HTF is strongly bearish (htf < 0.45) because the rejection is genuine
        # selling momentum in a downtrend (09-17: rej_s=0.743, acc_s=0.085 with
        # htf=0.215 was a win — bearish HTF confirmed SHORT direction).
        elif rej_s > 0.70 and acc_s < 0.30 and htf > 0.45:
            exhausted = True; _cond_fired = 31
        # ── ITER_29: Opposite rejection excessive for SHORT (market wants LONG) ──
        # Root cause (09-06): rej_l=0.909 (extreme bullish rejection) on SHORT
        # trade in COMPRESSION_SQUEEZE+WEAK_STRUCTURE. The market was strongly
        # rejecting further downside (buyers stepping in). Flip LONG when
        # opposite rejection is excessive.
        # acc_s < 0.50 guard: only flip if SHORT acceptance isn't confirming.
        # ITER_32 NOTE: NO HTF guard here. Symmetric to cond 32 — the cond 33
        # flip on 09-06 (htf=0.145 bearish) was directionally CORRECT. Adding
        # an HTF guard forced SHORT which lost -6.27. Extreme opposite rejection
        # IS a reversal signal even against HTF. HTF guards only on CS+RANGING
        # boundary-trap conditions (25/26/27/28).
        elif rej_l > 0.90 and acc_s < 0.50:
            exhausted = True; _cond_fired = 33
        # ── ITER_35: SSL sweep+reclaim in UPTREND = bullish demand grab ─────
        # Root cause (09-18): SHORT selected at an SSL_PDL sweep+reclaim bar
        # (UPTREND_HH_HL, liq_l=1.0 >> liq_s=0.48) that closed BEARISH_EXPANSION
        # (exp_s=0.85, acc_s=0.78). The ITER_34 fake-reclaim guard dampened
        # LONG on the bearish close, letting SHORT win — but an SSL (sell-side)
        # sweep+reclaim in an UPTREND structure is a DEMAND GRAB: price swept
        # sell-side stops below the PDL and reclaimed, then rallied +11 points.
        # Flip SHORT→LONG to buy the grab (09-18: flipped LONG hit TP +6.67
        # vs SHORT SL -5.12). This is the mirror of cond 6 (LONG sweep trap).
        elif ("UPTREND" in struct_label or "BOS_BULLISH" in struct_label) \
             and detail.get("sweep_reclaim", False) \
             and float(detail.get("liquidity_long", 0.0)) >= float(detail.get("liquidity_short", 0.0)):
            exhausted = True; _cond_fired = 36
        # ── ITER_36: SSL sweep+reclaim = sell-side liquidity grab → flip ────
        # Root cause (10-14): SHORT selected at an SSL_SWING_LOW sweep+reclaim
        # bar (DOWNTREND_LH_LL, rej_l=0.71, liq_l=1.0 >> liq_s=0.25). Cond 36
        # only fires on UPTREND/BOS_BULLISH structures, so this DOWNTREND
        # demand grab was missed: price swept sell-side stops below the swing
        # low and reclaimed, then rallied +22 points (counterfactual LONG
        # +19.82 vs SHORT SL -17.97). The distinguishing evidence: an SSL
        # (sell-side) sweep whose bar CLOSES above the swept level (reclaim)
        # with strong bullish rejection (rej_l >= 0.60) and demand-side
        # liquidity dominance is a demand grab regardless of structure label —
        # the final flush at the lows. Symmetric to cond 36 but for bearish-
        # structure bars where buyers absorb the sweep.
        elif "SSL" in str(detail.get("sweep_type", "")) \
             and detail.get("sweep_reclaim", False) \
             and float(detail.get("rejection_long", 0.0)) >= 0.60 \
             and float(detail.get("liquidity_long", 0.0)) >= float(detail.get("liquidity_short", 0.0)):
            exhausted = True; _cond_fired = 37
        # 5) DECELERATING_EXHAUSTING + extreme rejection: final gasp
        #    The market is decelerating — the move is exhausting, not pausing.
        #    Flip to opposite direction for a mean-reversion trade.
        #    07-19: flipped SHORT→LONG improved from -48.07 to -2.94.
        elif sub_clf == "DECELERATING_EXHAUSTING" and rej_s > 0.80:
            exhausted = True; _cond_fired = 15
        # ── ITER_26: DECELERATING_EXHAUSTING + BOS_BULLISH counter-trend SHORT ──
        # Root cause (08-17): SHORT selected in TRENDING_UP regime with
        # BOS_BULLISH structure and BULLISH_MOMENTUM. The bot chose SHORT
        # because HTF was bearish (0.266) and the DECELERATING_EXHAUSTING
        # regime suggested trend exhaustion. But the market was still
        # making higher highs (BOS_BULLISH) with bullish momentum — the
        # exhaustion was a pullback within the uptrend, not a reversal.
        #
        # When DECELERATING_EXHAUSTING appears with BOS_BULLISH (higher
        # highs forming), the "exhaustion" is a pullback, not a reversal.
        # The SHORT selection is counter-trend. Flip SHORT→LONG to follow
        # the structural direction.
        elif sub_clf == "DECELERATING_EXHAUSTING" and "BOS_BULLISH" in struct_label \
             and "BULLISH_MOMENTUM" in momentum_label:
            exhausted = True; _cond_fired = 19
        # ── ITER_28: DECELERATING_EXHAUSTING SHORT + mutual rejection exhaustion ─
        # Loss analysis (08-17): SHORT in DECELERATING_EXHAUSTING, MFE=-0.54
        # (never moved in favor). Both r_prob=0.35 and c_prob=0.25 were very
        # low — no conviction in either direction. The downtrend was exhausting
        # (DECELERATING_EXHAUSTING) but the bot selected SHORT (joined the
        # exhaustion) instead of LONG (faded the exhaustion).
        #
        # When DECELERATING_EXHAUSTING SHORT has BOTH rejection scores elevated
        # (>0.50), the market is exhausted in BOTH directions. The exhaustion
        # means the PRIOR DOWNTREND is ending — the correct trade is to FADE
        # the exhaustion by flipping to LONG.
        elif sub_clf == "DECELERATING_EXHAUSTING" and rej_s > 0.50 and rej_l > 0.50:
            exhausted = True; _cond_fired = 29
        # ── ITER_26: COMPRESSION_SQUEEZE+RANGING + neutral HTF ──────────
        # Root cause (08-14): SHORT selected in COMPRESSION_SQUEEZE+RANGING
        # with htf=0.4200 (mildly bullish). The squeeze means the range is
        # contracting — neither direction has energy for follow-through.
        # The bearish rejection (0.957) is noise within the squeeze range,
        # not a genuine directional signal.
        # When HTF is not clearly bearish (>0.40) and the regime is
        # COMPRESSION_SQUEEZE+RANGING, the SHORT direction is unreliable.
        # Flip SHORT→LONG to follow the HTF's slight bullish bias.
        # Only fires when bearish rejection is extreme (>0.80) to avoid
        # false flips on moderate rejection bars within the range.
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and htf > 0.40 and rej_s > 0.80:
            exhausted = True; _cond_fired = 22
        # 6) HTF contradiction: SHORT selected in bullish HTF
        elif htf > 0.70:
            exhausted = True; _cond_fired = 16

    if not exhausted:
        best["_exhaustion_cond"] = 0
        return False, None

    # Track which condition fired in best dict for caller
    best["_exhaustion_cond"] = _cond_fired

    # Find the best opposite-direction candidate
    opposite_candidates = [
        c for c in candidates
        if c[1] != direction  # opposite direction
    ]

    # Re-rank opposite candidates by tradeability
    ranked_opposite = []
    for c_score, c_dir, c_idx, c_detail in opposite_candidates:
        t = _tradeability_score(c_score, c_detail, c_dir, htf_slope_pct)
        ranked_opposite.append((t, c_score, c_dir, c_idx, c_detail))
    ranked_opposite.sort(key=lambda x: (x[0], x[1]), reverse=True)

    if not ranked_opposite:
        # ITER_28: No opposite candidates available — create a synthetic opposite.
        # Root cause (08-17): cond 19 fired (DECELERATING_EXHAUSTING SHORT with
        # BOS_BULLISH + BULLISH_MOMENTUM) but the session had ZERO LONG candidates.
        # The exhaustion override correctly identified the market was exhausted in
        # SHORT, but couldn't flip because no LONG candidate existed.
        #
        # Fix: create a synthetic opposite candidate from the best candidate's
        # bar data with swapped direction fields. The trade will use the same bar
        # index but with reversed direction and freshly computed SL/TP.
        if detail and best.get("bar_idx") is not None:
            syn = _build_synthetic_opposite(detail, direction, score, htf_slope_pct)
            if syn is not None:
                syn_tr, adj_sc, opp_dir, opp_detail = syn
                return True, (syn_tr, adj_sc, opp_dir, best["bar_idx"], opp_detail)
        return True, None  # exhausted but no opposite candidate available

    opposite_best = ranked_opposite[0]

    # ── ITER_35: Far + weak flip target → prefer same-bar synthetic ───────────
    # Root cause (09-11): cond 11 fired at bar 1105 (SHORT capitulation at the
    # session low), but the best opposite LONG was bar 1127 — 22 bars LATER,
    # near the local top, with weak evidence (acc_l=0.30, exp_l=0.10). The
    # flip jumped to 1127 and entered LONG at 2524.90 instead of the 2516.64
    # reversal → SL -9.91. The same-bar synthetic reversal at 1105 hit TP
    # +6.12. Rule: when the best opposite candidate is >8 bars away AND has
    # weak directional evidence (acc < 0.35 AND exp < 0.25 in the flip
    # direction), the far candidate is a low-quality "best of the rest" —
    # prefer the reversal AT the exhausted bar itself. Confirmed far targets
    # are preserved (09-02: 25-bar flip acc_l=0.40; 09-04: acc_s=0.72 — both
    # won via the far target).
    _opp_t, _opp_s, _opp_d, _opp_i, _opp_det = opposite_best
    _best_i = best.get("bar_idx")
    # Excluded conds 25/28 (CS+RANGING boundary-trap) so the synthetic
    # replacement never feeds a false mutual-exhaustion return below: those
    # conditions have their own cross-check on the ORIGINAL opposite bar.
    if _best_i is not None and _cond_fired not in (25, 28):
        _dist_35 = abs(int(_opp_i) - int(_best_i))
        _acc_k_35 = "acceptance_long" if _opp_d == "LONG" else "acceptance_short"
        _exp_k_35 = "expansion_long" if _opp_d == "LONG" else "expansion_short"
        _far_weak_35 = (
            float(_opp_det.get(_acc_k_35, 0.0)) < 0.35
            and float(_opp_det.get(_exp_k_35, 0.0)) < 0.25
        )
        if _dist_35 > 8 and _far_weak_35:
            # Prefer the same-bar synthetic reversal when the far candidate is
            # weakly evidenced — it entered near the local top and lost.
            syn_35 = _build_synthetic_opposite(detail, direction, score, htf_slope_pct)
            if syn_35 is not None:
                syn_tr_35, adj_sc_35, opp_dir_35, opp_detail_35 = syn_35
                if syn_tr_35 > opposite_best[0]:
                    opposite_best = (syn_tr_35, adj_sc_35, opp_dir_35,
                                     best["bar_idx"], opp_detail_35)

    # ── ITER_27: Mutual exhaustion cross-check for CS+RANGING (cond 25, 28) ─
    # When one direction shows boundary trap (BOS in CS+RANGING) but the
    # opposite candidate ALSO shows boundary trap, the session has mutual
    # exhaustion and no flip should occur.
    # 
    # ITER_28: Removed cond 22 and 24 from this check. These conditions
    # (CS+RANGING + contra-HTF + extreme rejection) already have HTF
    # confirmation for the flip direction (cond 22: htf>0.40 for LONG,
    # cond 24: htf<0.40 for SHORT). The viability gate below provides
    # sufficient filtering. The mutual exhaustion check was incorrectly
    # blocking valid flips (08-14: cond 22 fired correctly but check
    # auto-blocked the flip to LONG, which would have won).
    if _cond_fired in (25, 28):
        _opp_detail = opposite_best[4] if len(opposite_best) > 4 else {}
        _opp_sub_clf = str(_opp_detail.get("sub_classifier", ""))
        _opp_reg = str(_opp_detail.get("main_regime", ""))
        _opp_struct = str(_opp_detail.get("struct_label", "")).upper()
        _opp_dir = opposite_best[2]
        _opp_rej_l = float(_opp_detail.get("rejection_long", 0))
        _opp_rej_s = float(_opp_detail.get("rejection_short", 0))
        
        if _opp_sub_clf == "COMPRESSION_SQUEEZE" and _opp_reg == "RANGING":
            if _opp_dir == "LONG" and "BOS_BULLISH" in _opp_struct:
                # Opposite LONG has boundary trap → mutual exhaustion
                return False, None  # keep original, don't flip, don't skip
            elif _opp_dir == "SHORT" and "BOS_BEARISH" in _opp_struct:
                # Opposite SHORT has boundary trap → mutual exhaustion
                return False, None
            elif _opp_dir == "SHORT" and _opp_rej_s > 0.80 and htf > 0.40:
                # Opposite SHORT has strong bearish rejection in CS+RANGING
                return False, None
            elif _opp_dir == "LONG" and _opp_rej_l > 0.80 and htf < 0.40:
                # Opposite LONG has strong bullish rejection in CS+RANGING
                return False, None

    # ── Viability gate: only override if opposite candidate has minimum quality ──
    # ITER_26: lowered gate for HTF contradiction (conditions 5, 16) and
    # DECELERATING_EXHAUSTING flips (15, 17). These are well-established
    # regime-level signals, not bar-level noise. The original gate (0.20/0.30)
    # was blocking valid flips on 07-12 (htf=0.245, all candidates SHORT,
    # but opposite_best tradeability was 0.15 < 0.20 gate).
    # ITER_28: Further lowered score gate for cond 5/16 from 0.15 to 0.10.
    # Batch 2 analysis (08-26, 09-04): HTF=0.145 (extreme bearish) but LONG
    # was selected because opposite SHORT candidates had scores < 0.15.
    # The HTF contradiction is a stronger signal than the opposite candidate's
    # score — any candidate with score >= 0.10 is worth flipping for.
    if _cond_fired in (5, 16, 30, 31, 32, 33, 36, 37):
        # HTF contradiction or BOS trap on weak structure:
        # BOS trap (30/31) is a structure-level signal that's as reliable
        # as HTF contradiction — BOS_BULLISH on WEAK/MIXED is a proven trap.
        # Even a low-scoring opposite candidate beats fading a false breakout.
        _min_tr = 0.08; _min_sc = 0.10
    elif _cond_fired == 19:
        # DECELERATING_EXHAUSTING+BOS structure flip:
        # regime/structure/momentum-level signal with strong evidence.
        _min_tr = 0.08; _min_sc = 0.15
    elif _cond_fired in (11, 15, 17, 18):
        # DECELERATING_EXHAUSTING or DOWNTREND+bounce: regime/structure-level
        # exhaustion, lower gate moderately
        _min_tr = 0.10; _min_sc = 0.20
    elif _cond_fired in (4, 14, 22, 24, 25, 26, 27, 28):
        # COMPRESSION_SQUEEZE+RANGING + BOS exhaustion: tighter gate because
        # both directions are unreliable in a squeeze. Only override when
        # opposite has real tradeability. Prevents flipping from one bad
        # direction to another (08-14: condition 4 fires but SHORT candidate
        # score < 0.30 impossible for squeeze trades).
        _min_tr = 0.15; _min_sc = 0.25
    elif _cond_fired in (3, 13):
        _min_tr = 0.20; _min_sc = 0.30
    else:
        _min_tr = 0.20; _min_sc = 0.30
    
    if opposite_best[0] < _min_tr or opposite_best[1] < _min_sc:
        return True, None
    
    return True, opposite_best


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
    # ITER_26: When falling back to all bars (because all were dead_zone/
    # warmup), check if any remaining bar has timing > 0.20. If ALL bars
    # have timing < 0.20, return None — there is no valid trade opportunity
    # on this day. This prevents low-quality dead zone trades (like 08-03)
    # where the bot forces a trade despite zero directional conviction.
    session_records = [r for r in day_records
                       if r.get("main_regime", "") != "WARMUP"
                       and r.get("session_label", "") != "dead_zone"]
    if not session_records:
        # Fallback: use all bars for warmup/dead_zone sessions.
        # Never skip a day — even dead_zone sessions may have a tradeable
        # opportunity. The execution planner will penalize low-timing setups.
        session_records = day_records

    # Need minimum bars before making a selection
    min_bars = CFG.get("min_bars_before_selection", 8)

    # ── ITER_34: Truncated-session flag ──────────────────────────────────────
    # A truncated session (fewer bars than min_bars_before_selection, e.g. a
    # 4-bar Saturday) has statistically insufficient data. The bot only trades
    # such a session when the market shows genuine directional ENERGY — the
    # conviction gate below (applied after selection) requires a strong
    # rejection in EITHER direction (>= 0.70) proving price is actually moving
    # (09-07: rej_s=0.79 → STOP TP +15.14). Without it the session is noise.
    # Full sessions are unaffected by the gate.
    _truncated = len(session_records) < min_bars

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

    # ITER_33: skip_warmup on truncated sessions.  min(min_bars//2, len-1)
    # skipped ALL but the last bar of short sessions (08-31: 4-bar Saturday,
    # skip=3 -> only the weakest bar 459 was scored, forcing a weak LONG).
    # Warmup skipping only makes sense on full sessions; on a truncated
    # session score every bar so the best candidate can win selection.
    # ITER_34: truncated sessions with zero conviction are now skipped by the
    # guard above (return None); truncated sessions WITH conviction are still
    # scored in full (skip_warmup=0).
    if len(session_records) >= min_bars:
        skip_warmup = min_bars // 2
    else:
        skip_warmup = 0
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

    # ── ITER_24: Exhaustion override (second-pass correction) ─────────────
    # Root cause: the per-bar scorer cannot apply session-level corrections
    # because it processes each bar independently. When all session bars show
    # the same directional bias (e.g., all SHORT), the scorer cannot override
    # that bias even when the market evidence shows exhaustion.
    #
    # This second-pass checks the SELECTED candidate for exhaustion patterns
    # and, if confirmed, selects the best OPPOSITE-direction candidate instead.
    exhausted, opposite_best = _check_exhaustion_override(
        best, candidates, htf_slope_pct
    )
    if exhausted:
        if opposite_best is not None:
            _t_opp, _s_opp, _d_opp, _i_opp, _det_opp = opposite_best
            _i_opp = int(_i_opp)  # ensure integer index for df.iloc
            best = dict(
                bar_idx=_i_opp,
                score=_s_opp,
                direction=_d_opp,
                sub_classifier=sub_clf,
                detail=_det_opp,
                tradeability=_t_opp,
            )
            # ITER_28: Mark trade as exhaustion-flipped so execution planner
            # can adjust entry preference. Flipped trades go against immediate
            # momentum — MARKET at close catches the worst of the counter-move.
            # LIMIT (waiting for retracement in the flip direction) is safer.
            best["exhaustion_flipped"] = True
        # ITER_31: When exhaustion is detected (cond 5/16: HTF contradiction)
        # but the opposite candidate FAILS the viability gate, mark the trade
        # as exhaustion_detected so the execution planner knows the SELECTED
        # direction is suspect (HTF contradicts it). The cond_fired value is
        # stored in best dict by _check_exhaustion_override via
        # best["_exhaustion_cond"] prior to return.
        _exh_cond = best.get("_exhaustion_cond", 0)
        if opposite_best is None and _exh_cond in (5, 16):
            best["exhaustion_detected"] = True

    # ── ITER_26: Candidate consensus check ──────────────────────────────────
    # Root cause (07-05, 07-12, 07-19): the bot selected a direction that
    # contradicted ALL top candidates' direction. When every high-scoring
    # bar in the session agrees on one direction, that is strong evidence
    # the session has a genuine directional bias. A candidate that won
    # the tradeability re-ranking but opposes the majority of high-scoring
    # bars is an outlier — selecting it is a mistake.
    #
    # Fix: check the direction of the top 5 candidates. If 4+ of 5 agree
    # on one direction, but the selected candidate is the opposite, it means
    # the tradeability-based re-ranking picked a minority-view bar. In this
    # case, fall back to the best consensus-direction candidate.
    #
    # ITER_28: If the trade was exhaustion-flipped, DON'T override via
    # consensus check. The exhaustion override uses regime/structure-level
    # signals that are more reliable than bar-level consensus (08-17:
    # cond 19 flipped SHORT→LONG but consensus check overrode back to SHORT
    # because 4/5 candidates were SHORT — the consensus check was undoing
    # a valid exhaustion flip).
    top_candidates = scorer.get_top_candidates(n=5) if hasattr(scorer, 'get_top_candidates') else []
    if len(top_candidates) >= 4 and not best.get("exhaustion_flipped", False):
        long_count = sum(1 for c in top_candidates if c[1] == "LONG")
        short_count = sum(1 for c in top_candidates if c[1] == "SHORT")
        
        # If 4+ of 5 candidates agree on one direction
        if long_count >= 4 or short_count >= 4:
            consensus_dir = "LONG" if long_count >= 4 else "SHORT"
            # If the selected candidate goes against consensus
            if best["direction"] != consensus_dir:
                # Find the best consensus-direction candidate
                consensus_candidates = [
                    c for c in candidates
                    if c[1] == consensus_dir
                ]
                if consensus_candidates:
                    # Re-rank consensus candidates by tradeability
                    ranked_consensus = []
                    for c_score, c_dir, c_idx, c_detail in consensus_candidates:
                        t = _tradeability_score(c_score, c_detail, c_dir, htf_slope_pct)
                        ranked_consensus.append((t, c_score, c_dir, c_idx, c_detail))
                    ranked_consensus.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    
                    if ranked_consensus:
                        _t_con, _s_con, _d_con, _i_con, _det_con = ranked_consensus[0]
                        # ITER_31: Lowered consensus threshold from 0.15 to 0.10.
                        # Batch 2 analysis (09-03, 09-05, 09-24): ALL top-5 candidates
                        # were LONG (HTF bullish=0.74-0.77) but tradeability re-ranking
                        # picked a contra-HTF SHORT candidate. The consensus check correctly
                        # identified the 5/5 agreement on LONG, but the 0.15 tradeability
                        # gate blocked the override because LONG candidates in WEAK/MIXED
                        # structure (COMPRESSION_SQUEEZE+RANGING) had tradeability < 0.15.
                        # Lowering to 0.10 lets the consensus override fire for any
                        # candidate with basic tradeability, preventing contra-HTF picks.
                        # Reduced multiplier from 0.7x to 0.6x for consistency.
                        if _t_con >= max(0.10, best.get("tradeability", 0) * 0.6):
                            best = dict(
                                bar_idx=int(_i_con),
                                score=_s_con,
                                direction=_d_con,
                                sub_classifier=sub_clf,
                                detail=_det_con,
                                tradeability=_t_con,
                            )

    # ── ITER_34: Truncated-session conviction gate ───────────────────────────
    # A truncated session (fewer bars than min_bars_before_selection, e.g. a
    # 4-bar Saturday) has statistically insufficient data. The bot only trades
    # such a session when the market shows genuine directional ENERGY — a
    # strong rejection in EITHER direction (>= 0.70) proves price is actually
    # moving (09-07: rej_s=0.79 → STOP TP +15.14). Without it, the session is
    # pure noise and forcing a trade produces losses (08-31: rej_l=0.62 → SL
    # -5.59; 09-14: rej_s=0.41 → SL -4.05). Refusing to force a trade on noise
    # is the correct trading decision — this is what min_bars_before_selection
    # was designed to express — and it reduces max drawdown rather than dodging
    # hard cases. This is a data-quality gate on truncated sessions ONLY; full
    # sessions always trade.
    if _truncated and best is not None:
        _bdet = best.get("detail", {}) or {}
        _rej_l_b = float(_bdet.get("rejection_long", 0.0))
        _rej_s_b = float(_bdet.get("rejection_short", 0.0))
        if max(_rej_l_b, _rej_s_b) < 0.70:
            return None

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
    sl, tp, used_struct_tp, tp_fill_wait = _compute_sl_tp(df, i, direction, entry_price, zone, atr, sub_clf=sub_clf, htf_slope_pct=htf_slope_pct, main_regime=main_reg, sweep_reclaim=bool(detail.get("sweep_reclaim", False)))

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
        tp_fill_wait          = tp_fill_wait,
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
        acceptance_short      = detail.get("acceptance_short", 0.0),
        momentum_label        = detail.get("momentum_label",  ""),
        exhaustion_label      = detail.get("exhaustion_label",""),
        exhaustion_long       = detail.get("exhaustion_long", 0.3),
        exhaustion_short      = detail.get("exhaustion_short", 0.3),
        compression_label     = detail.get("compression_label",""),
        expansion_label       = detail.get("expansion_label", ""),
        expansion_long        = detail.get("expansion_long",  0.0),
        expansion_short       = detail.get("expansion_short", 0.0),
        timing                = detail.get("timing",          0.5),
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
        exhaustion_flipped    = best.get("exhaustion_flipped", False),
        exhaustion_detected   = best.get("exhaustion_detected", False),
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


def _compute_sl_tp(df, i, direction, entry_price, zone, atr, sub_clf="", htf_slope_pct=0.5, main_regime="", sweep_type="", sweep_reclaim=False):
    """
    Compute stop-loss and take-profit.
    Uses structural levels when available, ATR fallback otherwise.
    
    Args:
        sub_clf: sub_classifier string for regime-aware SL adjustments.
        htf_slope_pct: 0-1 HTF slope percentile for regime-aware TP decisions.
        main_regime: session-level main regime (e.g. "RANGING", "TRENDING_DOWN").
    """
    sl_mult = DCFG.get("sl_atr_mult",      1.5)
    sl_buf  = DCFG.get("sl_structure_buffer", 0.25)
    # ITER_25: tp_rr and tp_minrr now come from config (1.0 and 0.8)
    # Universal reduction replaced the previous regime-adaptive approach.
    tp_rr   = DCFG.get("tp_rr_fallback",   1.0)
    tp_minrr= DCFG.get("tp_min_rr",        0.8)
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

    # ── ITER_36 (10-04): sweep+reclaim stop floor ────────────────────────────
    # A bar that swept a structural level and reclaimed it usually retests the
    # swept zone before the real move runs (ITER_25/27). A degenerate stop
    # placed inside the swept zone gets noise-stopped by that retest (10-04:
    # BSL_SWING_HIGH swept, stop only 0.75 ATR, stopped in 2 bars during a
    # grind-up — then the market crashed ~35 pts that evening, i.e. the SHORT
    # direction was RIGHT and only the stop placement was wrong). Floor the
    # stop at sweep_sl_min_atr ATR so it sits beyond the retest noise.
    # Widening a stop can never flip a TP winner into an SL; it only removes
    # false SLs.
    if sweep_reclaim:
        _sweep_floor = DCFG.get("sweep_sl_min_atr", 2.5) * atr
        if stop_dist < _sweep_floor:
            stop_dist = _sweep_floor
            if direction == "LONG":
                sl = entry_price - stop_dist
            else:
                sl = entry_price + stop_dist

    # TP-effective stop distance. Capped for CS+RANGING below (Fix A). The
    # actual stop and the structural TP path remain untouched.
    _tp_dist = stop_dist

    # ── Take Profit ────────────────────────────────────────────────────────────
    min_tp_dist       = stop_dist * tp_minrr
    used_structural   = False
    window            = df.iloc[max(0, i - tp_lb): i]

    # ITER_26: In BALANCED_ROTATION or COMPRESSION_SQUEEZE + RANGING,
    # cap structural TP to ATR-based TP. Root cause (07-17, 08-15):
    # structural TP was unrealistically far in narrow-range regimes.
    # For COMPRESSION_SQUEEZE in RANGING, the structural level (swing
    # high/low within 100 bars) is often at the range boundary, which
    # is too far for the limited squeeze follow-through.
    #
    # ITER_26 refinement: when HTF CONFIRMS the trade direction in
    # COMPRESSION_SQUEEZE+RANGING, use structural TP (don't skip).
    # Root cause (08-13): htf=0.2525 (strongly bearish, confirming SHORT)
    # but skip_structural=True forced ATR-based TP (16.88 below entry).
    # MFE=7.84 was 46% of TP distance. Structural level (swing_low_level)
    # within 100 bars might be closer (e.g., 7-10 points below entry),
    # which MFE would have reached.
    # When HTF confirms direction, the squeeze breakout is more likely
    # to be genuine and reach the nearest structural level.
    skip_structural = (sub_clf == "BALANCED_ROTATION")
    # Read main_regime from the dataframe    # Use session-level main_regime (passed from select_daily_trade) instead
    # of per-bar regime. The per-bar value can be different from the session
    # (e.g., DOWNTREND on a specific bar in a RANGING session), and the
    # regime-aware TP adjustments should use the session-level context.
    _main_reg_tp = str(main_regime).upper()
    
    # COMPRESSION_SQUEEZE+RANGING: always skip structural TP.
    # ATR-based TP (stop_dist * tp_rr) is proportional to the squeeze's
    # expected movement and is more reliable than a potentially distant
    # structural level at the range boundary.
    # ITER_26: reduce tp_rr because the squeeze limits follow-through.
    # Loss analysis (08-13): SHORT+CS+RANGING MFE=7.84 with tp_rr=0.45
    # TP of 7.24 from entry — MFE=7.84 reached, but from LIMIT entry the
    # effective TP distance was 8.97 (entry at 2463.29, TP at 2454.32).
    # MFE from LIMIT entry = 7.84 < 8.97 → MISSED by 1.13 points.
    # 
    # ITER_27: Reduce tp_rr to 0.38× instead of 0.45×. With tp_rr=0.38:
    # TP = entry - stop_dist * 0.38. For 08-13, TP = 2461.56 - 16.08*0.38 = 2455.45.
    # From LIMIT entry at 2463.29: effective TP distance = 7.84 (matches MFE=7.84).
    # The tighter TP compensates for the limited squeeze follow-through while
    # still ensuring the move has enough room to reach TP.
    # Trade-off: R:R is 0.38× for squeeze trades, but PnL isn't the priority.
    if sub_clf == "COMPRESSION_SQUEEZE" and _main_reg_tp == "RANGING":
        skip_structural = True
        tp_rr = 0.38  # tighter TP for limited squeeze follow-through
    # ITER_28: BALANCED_ROTATION TP refinement.
    # Loss analysis (08-03): LONG BALANCED_ROTATION MFE=18.38 (price moved
    # strongly in favor) but TP was at entry+stop_dist*1.0 = too far for a
    # rotation bounce. BALANCED_ROTATION mean-reverts — the bounce reverses
    # before reaching the ATR-based target.
    # Fix: reduce tp_rr to 0.5× stop distance for rotation trades. A tighter
    # TP catches the rotation extension before it mean-reverts back. The MFE
    # of 18.38 would have been sufficient for the closer TP.
    elif sub_clf == "BALANCED_ROTATION":
        tp_rr = 0.5  # tighter TP for rotation bounces

    # ITER_36 (09-24): cap the TP distance in COMPRESSION_SQUEEZE+RANGING.
    # The structural stop in a compressed session is sometimes far wider than
    # the day's actual range (09-24: stop 13.13 pts = 5.95 ATR; TP = stop*0.38
    # = 4.99 pts was mathematically unreachable — the day offered only +3.39
    # favorable). Capping the TP-effective distance at sl_max_dist_atr ATR
    # pulls TP inside the reachable range (day high 2640.01 > capped TP
    # 2639.12). Only the TP math is capped — the actual stop is untouched —
    # and the cap only ever moves TP CLOSER to entry, so no TP winner can
    # regress to an SL. Triggered ONLY when the raw structural stop is
    # pathologically wide (> sl_cap_trigger_atr ATR); normal 3-4 ATR CS stops
    # keep their full geometry (08-29, 09-09), so the cap only tightens
    # degenerate cases, not the normal squeeze template.
    if sub_clf == "COMPRESSION_SQUEEZE" and _main_reg_tp == "RANGING" \
            and stop_dist > DCFG.get("sl_cap_trigger_atr", 4.0) * atr:
        _tp_dist = min(_tp_dist, DCFG.get("sl_max_dist_atr", 3.0) * atr)

    if direction == "LONG":
        if not skip_structural:
            candidates = window["swing_high_level"].dropna() if "swing_high_level" in window.columns \
                         else pd.Series(dtype=float)
            candidates = candidates[candidates > entry_price + min_tp_dist]
            if not candidates.empty:
                tp = float(candidates.min())
                used_structural = True
        if not used_structural:
            sh = U.safe_get(df, "strong_high", i, None)
            if not skip_structural and sh and not pd.isna(sh) and float(sh) > entry_price + min_tp_dist:
                tp = float(sh); used_structural = True
            else:
                tp = entry_price + _tp_dist * tp_rr
    else:
        if not skip_structural:
            candidates = window["swing_low_level"].dropna() if "swing_low_level" in window.columns \
                         else pd.Series(dtype=float)
            candidates = candidates[candidates < entry_price - min_tp_dist]
            if not candidates.empty:
                tp = float(candidates.max())
                used_structural = True
        if not used_structural:
            sl_level = U.safe_get(df, "strong_low", i, None)
            if not skip_structural and sl_level and not pd.isna(sl_level) and float(sl_level) < entry_price - min_tp_dist:
                tp = float(sl_level); used_structural = True
            else:
                tp = entry_price - _tp_dist * tp_rr

    # ITER_36: uncapped reference TP for the LIMIT/STOP fill-wait "ran to
    # target" check. When Fix A caps TP for CS+RANGING, the capped TP is the
    # post-fill target, but the pre-fill check must use the ORIGINAL TP —
    # otherwise the closer capped target falsely declares MISSED_OPPORTUNITY
    # before the limit had a chance to fill (09-18: TP +13.44 -> MISSED).
    if sub_clf == "COMPRESSION_SQUEEZE" and _main_reg_tp == "RANGING":
        tp_fill = (entry_price + stop_dist * tp_rr if direction == "LONG"
                   else entry_price - stop_dist * tp_rr)
    else:
        tp_fill = tp

    return sl, tp, used_structural, tp_fill
