"""
behavior.py — Layer 2: Independent behavior scoring engines.

Each engine analyzes a specific market behavior and returns:
  - A LONG score (0.0 to 1.0): probability this behavior favors going long
  - A SHORT score (0.0 to 1.0): probability this behavior favors going short

These scores are computed for EVERY bar, across multi-bar windows.
The engines do NOT make trade decisions — they only describe evidence.

Philosophy:
  "Candle patterns are surface expressions of deeper market behavior.
   Detect the behavior, not the pattern."

Behaviors detected:
  1. RejectionEngine     — price tried to move one way and failed
  2. AcceptanceEngine    — price held above/below a level and continued
  3. MomentumEngine      — who is in directional control right now
  4. ExhaustionEngine    — the current move is losing strength
  5. CompressionEngine   — the market is coiling / tightening
  6. ExpansionEngine     — the market is breaking free with displacement
  7. TimingEngine        — session quality for this bar
"""

import numpy as np
import pandas as pd
from .config import BEHAVIOR as CFG
from . import utils as U


# ─── BASE ENGINE ─────────────────────────────────────────────────────────────

class BehaviorResult:
    """Container for behavior engine output at a single bar."""
    __slots__ = ["long_score", "short_score", "evidence", "label"]

    def __init__(self, long_score: float, short_score: float,
                 evidence: dict = None, label: str = ""):
        self.long_score  = float(np.clip(long_score,  0.0, 1.0))
        self.short_score = float(np.clip(short_score, 0.0, 1.0))
        self.evidence    = evidence or {}
        self.label       = label

    def to_dict(self) -> dict:
        return dict(long=self.long_score, short=self.short_score,
                    label=self.label, **self.evidence)


# ─── 1. REJECTION ENGINE ─────────────────────────────────────────────────────

class RejectionEngine:
    """
    Measures whether price tried to move in a direction but failed and reversed.

    Bullish rejection (long signal):
      - Price dipped lower but closed well above the low
      - Significant lower wick relative to body and range
      - Close above midpoint of the bar

    Bearish rejection (short signal):
      - Price pushed higher but closed near the low
      - Significant upper wick relative to body and range
      - Close below midpoint of the bar

    Multi-bar: several consecutive rejection bars reinforce the signal.
    ATR-normalized so it works across all volatility regimes.
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 1:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        # Immediate bar rejection features
        close_pos = g("close_pos", 0.5)    # 0=at low, 1=at high
        l_wick    = g("lower_wick_body", 0.0)  # lower wick / body
        u_wick    = g("upper_wick_body", 0.0)  # upper wick / body
        l_wick_r  = g("lower_wick_range", 0.0) # lower wick / range
        u_wick_r  = g("upper_wick_range", 0.0) # upper wick / range
        body_r    = g("body_ratio", 0.5)
        cdir      = g("candle_dir", 0.0)
        l_wick_atr= g("lower_wick_atr", 0.0)
        u_wick_atr= g("upper_wick_atr", 0.0)
        lw_pct    = g("lower_wick_pct", 0.5)
        uw_pct    = g("upper_wick_pct", 0.5)

        # Multi-bar: rolling close position and direction
        avg_close_5  = g("avg_close_pos_5",  0.5)
        avg_close_10 = g("avg_close_pos_10", 0.5)
        net_dir_5    = g("net_dir_5",  0.0)   # +1=all bull, -1=all bear

        # ── BULLISH REJECTION SCORE ───────────────────────────────────────────
        # Components (each 0-1):
        # 1. Lower wick magnitude (ATR-percentile normalized)
        bull_wick  = lw_pct   # large lower wick relative to history

        # 2. Close above midpoint (high close_pos = rejection confirmed)
        bull_close = U.sigmoid_score(close_pos, center=0.50, steepness=8)

        # 3. Wick-to-body ratio (tail is larger than body)
        bull_ratio = U.sigmoid_score(l_wick, center=CFG["rejection_wick_pct_threshold"], steepness=6)

        # 4. Multi-bar: prior bars also showing bullish tendency
        bull_multi = U.sigmoid_score(avg_close_5, center=0.50, steepness=6)

        # 5. Wick percentage of range (captures both large and small ATR environments)
        bull_wick_r = U.sigmoid_score(l_wick_r, center=0.30, steepness=8)

        # Weighted combination
        bull_score = (
            0.30 * bull_wick   +
            0.25 * bull_close  +
            0.20 * bull_ratio  +
            0.15 * bull_wick_r +
            0.10 * bull_multi
        )

        # ── BEARISH REJECTION SCORE ───────────────────────────────────────────
        bear_wick  = uw_pct
        bear_close = U.sigmoid_score(1.0 - close_pos, center=0.50, steepness=8)
        bear_ratio = U.sigmoid_score(u_wick, center=CFG["rejection_wick_pct_threshold"], steepness=6)
        bear_multi = U.sigmoid_score(1.0 - avg_close_5, center=0.50, steepness=6)
        bear_wick_r= U.sigmoid_score(u_wick_r, center=0.30, steepness=8)

        bear_score = (
            0.30 * bear_wick   +
            0.25 * bear_close  +
            0.20 * bear_ratio  +
            0.15 * bear_wick_r +
            0.10 * bear_multi
        )

        # Suppress weak signals (low wick = no rejection)
        if l_wick_atr < 0.10:
            bull_score *= 0.3
        if u_wick_atr < 0.10:
            bear_score *= 0.3

        # Label for narrative
        if bull_score > 0.65:
            label = "STRONG_BULLISH_REJECTION"
        elif bull_score > bear_score and bull_score > 0.45:
            label = "BULLISH_REJECTION"
        elif bear_score > 0.65:
            label = "STRONG_BEARISH_REJECTION"
        elif bear_score > bull_score and bear_score > 0.45:
            label = "BEARISH_REJECTION"
        else:
            label = "NEUTRAL"

        return BehaviorResult(
            long_score=bull_score, short_score=bear_score,
            evidence=dict(lower_wick_pct=lw_pct, upper_wick_pct=uw_pct,
                          close_pos=close_pos, body_ratio=body_r),
            label=label
        )


# ─── 2. ACCEPTANCE ENGINE ─────────────────────────────────────────────────────

class AcceptanceEngine:
    """
    Measures whether price is ACCEPTING a position (holding above/below a level).

    Bullish acceptance:
      - Price consistently closing near the top of recent range
      - Full-bodied bullish candles (buyers in control)
      - Multiple bars closing above a recently broken level

    Bearish acceptance:
      - Price consistently closing near the bottom of recent range
      - Full-bodied bearish candles
      - Multiple bars closing below a recently broken level
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 5:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        body_r      = g("body_ratio", 0.5)
        close_pos   = g("close_pos",  0.5)
        body_atr    = g("body_atr",   0.0)
        cdir        = g("candle_dir", 0.0)
        avg_close_5 = g("avg_close_pos_5", 0.5)
        avg_close_10= g("avg_close_pos_10", 0.5)
        net_dir_5   = g("net_dir_5",  0.0)
        net_dir_10  = g("net_dir_10", 0.0)
        avg_body_5  = g("avg_body_atr_5", 0.0)

        # Minimum body size filter
        has_body = float(body_atr > CFG["acceptance_min_body_atr"])

        # ── BULLISH ACCEPTANCE ────────────────────────────────────────────────
        # 1. Current bar: bullish body closing near top
        bull_bar   = float(cdir > 0) * U.sigmoid_score(close_pos, 0.60, 6) * has_body
        # 2. Consistent high closes over 5 bars
        bull_cons  = U.sigmoid_score(avg_close_5, 0.60, 8)
        # 3. Net direction over 5 bars (mostly bullish)
        bull_dir   = U.sigmoid_score(net_dir_5, 0.30, 4)
        # 4. Full bodies = clean acceptance (no rejection wicks)
        bull_body  = U.sigmoid_score(body_r, 0.55, 6)
        # 5. Recent average body size — acceptance needs substance
        bull_subst = U.sigmoid_score(avg_body_5, 0.3, 8)

        bull_score = (
            0.25 * bull_bar   +
            0.30 * bull_cons  +
            0.20 * bull_dir   +
            0.15 * bull_body  +
            0.10 * bull_subst
        )

        # ── BEARISH ACCEPTANCE ────────────────────────────────────────────────
        bear_bar   = float(cdir < 0) * U.sigmoid_score(1.0 - close_pos, 0.60, 6) * has_body
        bear_cons  = U.sigmoid_score(1.0 - avg_close_5, 0.60, 8)
        bear_dir   = U.sigmoid_score(-net_dir_5, 0.30, 4)
        bear_body  = U.sigmoid_score(body_r, 0.55, 6)
        bear_subst = U.sigmoid_score(avg_body_5, 0.3, 8)

        bear_score = (
            0.25 * bear_bar   +
            0.30 * bear_cons  +
            0.20 * bear_dir   +
            0.15 * bear_body  +
            0.10 * bear_subst
        )

        label = (
            "BULLISH_ACCEPTANCE" if bull_score > bear_score and bull_score > 0.5 else
            "BEARISH_ACCEPTANCE" if bear_score > bull_score and bear_score > 0.5 else
            "NEUTRAL"
        )

        return BehaviorResult(
            long_score=bull_score, short_score=bear_score,
            evidence=dict(body_ratio=body_r, close_pos=close_pos,
                          net_dir_5=net_dir_5, avg_close_5=avg_close_5),
            label=label
        )


# ─── 3. MOMENTUM ENGINE ───────────────────────────────────────────────────────

class MomentumEngine:
    """
    Measures who is in directional control.

    Strong bullish momentum:
      - Linear regression slope strongly positive
      - Consecutive bullish bodies
      - Price ROC increasing

    Strong bearish momentum:
      - LR slope strongly negative
      - Consecutive bearish bodies
      - Price ROC decreasing
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 5:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        lr_long   = g("lr_align_long",  0.5)
        lr_short  = g("lr_align_short", 0.5)
        lr_z      = g("lr_slope_z",     0.0)
        price_z   = g("price_z",        0.0)
        net_dir_5 = g("net_dir_5",      0.0)
        net_dir_10= g("net_dir_10",     0.0)
        mom_ratio = g("momentum_ratio", 1.0)  # slope vs prior slope

        # Body slope: bodies getting bigger in the trend direction
        body_slope= g("body_slope_5",   0.0)

        # ── BULLISH MOMENTUM ──────────────────────────────────────────────────
        bull_lr    = lr_long                                          # LR slope aligned up
        bull_prz   = U.sigmoid_score(price_z,  center=0.3, steepness=2)  # positive ROC
        bull_consec= U.sigmoid_score(net_dir_5, center=0.3, steepness=5) # consecutive bullish
        bull_accel = U.sigmoid_score(min(mom_ratio, 3.0), center=1.0, steepness=2)  # accelerating
        bull_body  = U.sigmoid_score(body_slope, center=0.0, steepness=3) # bodies growing

        bull_score = (
            0.35 * bull_lr     +
            0.20 * bull_prz    +
            0.25 * bull_consec +
            0.10 * bull_accel  +
            0.10 * bull_body
        )

        # ── BEARISH MOMENTUM ──────────────────────────────────────────────────
        bear_lr    = lr_short
        bear_prz   = U.sigmoid_score(-price_z, center=0.3, steepness=2)
        bear_consec= U.sigmoid_score(-net_dir_5, center=0.3, steepness=5)
        bear_accel = U.sigmoid_score(min(mom_ratio, 3.0), center=1.0, steepness=2)
        bear_body  = U.sigmoid_score(-body_slope, center=0.0, steepness=3)

        bear_score = (
            0.35 * bear_lr     +
            0.20 * bear_prz    +
            0.25 * bear_consec +
            0.10 * bear_accel  +
            0.10 * bear_body
        )

        if abs(lr_z) < 0.2 and abs(net_dir_5) < 0.2:
            label = "NO_CLEAR_MOMENTUM"
        elif bull_score > bear_score and bull_score > 0.55:
            label = "BULLISH_MOMENTUM" + ("_STRONG" if bull_score > 0.72 else "")
        elif bear_score > bull_score and bear_score > 0.55:
            label = "BEARISH_MOMENTUM" + ("_STRONG" if bear_score > 0.72 else "")
        else:
            label = "NEUTRAL_MOMENTUM"

        return BehaviorResult(
            long_score=bull_score, short_score=bear_score,
            evidence=dict(lr_slope_z=lr_z, net_dir_5=net_dir_5,
                          momentum_ratio=mom_ratio),
            label=label
        )


# ─── 4. EXHAUSTION ENGINE ─────────────────────────────────────────────────────

class ExhaustionEngine:
    """
    Measures whether the current move is losing strength.

    Exhaustion signals (can lead to reversal in either direction):
      - Momentum fade: displacement decelerating
      - Overextension: price in extreme percentile of recent range
      - Wick growth: wicks getting larger relative to bodies (buyers/sellers losing grip)
      - Body shrinkage: follow-through weakening

    This engine returns:
      - long_score: exhaustion favors a LONG (bearish move is exhausting)
      - short_score: exhaustion favors a SHORT (bullish move is exhausting)
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 10:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        fade      = g("momentum_fade_score", 0.5)   # high = displacement slowing
        price_z   = g("price_z", 0.0)               # how far extended
        price_pos = g(f"price_pos_{CFG['exhaustion_fade_window'] * 4}", 0.5)
        disp_pct  = g("disp_pct", 0.5)
        avg_wick_5= g("avg_wick_atr_5", 0.0)
        avg_wick_10=g("avg_wick_atr_10", 0.0)
        avg_body_5= g("avg_body_atr_5", 0.0)
        avg_body_10=g("avg_body_atr_10", 0.0)
        net_dir_5 = g("net_dir_5", 0.0)
        body_slope= g("body_slope_5", 0.0)

        # Wick growth: recent bars showing larger wicks (exhaustion marker)
        wick_growth = float(avg_wick_5 > avg_wick_10)

        # Body shrinkage: bodies getting smaller (follow-through fading)
        body_shrink = float(body_slope < 0)

        # ── BEARISH EXHAUSTION → supports LONG (bears running out of steam) ──
        bear_exhaust_price = U.sigmoid_score(1.0 - price_pos, center=0.75, steepness=8)  # near low
        bear_exhaust_fade  = fade   # overall displacement slowing
        bear_exhaust_dir   = U.sigmoid_score(-net_dir_5, center=0.4, steepness=6)  # bearish run
        bear_wick_grow     = float(wick_growth and net_dir_5 < -0.2) * fade

        long_ex_score = (
            0.30 * bear_exhaust_price +
            0.30 * bear_exhaust_fade  +
            0.20 * bear_exhaust_dir   +
            0.20 * bear_wick_grow
        )

        # ── BULLISH EXHAUSTION → supports SHORT (bulls running out of steam) ─
        bull_exhaust_price = U.sigmoid_score(price_pos, center=0.75, steepness=8)  # near high
        bull_exhaust_fade  = fade
        bull_exhaust_dir   = U.sigmoid_score(net_dir_5, center=0.4, steepness=6)
        bull_wick_grow     = float(wick_growth and net_dir_5 > 0.2) * fade

        short_ex_score = (
            0.30 * bull_exhaust_price +
            0.30 * bull_exhaust_fade  +
            0.20 * bull_exhaust_dir   +
            0.20 * bull_wick_grow
        )

        # Suppress if momentum is still very strong (don't fade healthy moves)
        if abs(net_dir_5) > 0.8 and disp_pct < 0.7:
            long_ex_score  *= 0.5
            short_ex_score *= 0.5

        label = (
            "BEARISH_EXHAUSTION" if long_ex_score > short_ex_score and long_ex_score > 0.5 else
            "BULLISH_EXHAUSTION" if short_ex_score > long_ex_score and short_ex_score > 0.5 else
            "NO_EXHAUSTION"
        )

        return BehaviorResult(
            long_score=long_ex_score, short_score=short_ex_score,
            evidence=dict(momentum_fade=fade, price_pos=price_pos,
                          wick_growth=wick_growth, body_shrink=body_shrink),
            label=label
        )


# ─── 5. COMPRESSION ENGINE ────────────────────────────────────────────────────

class CompressionEngine:
    """
    Measures whether the market is coiling / tightening.

    High compression = pre-breakout spring:
      - BB width in low percentile (squeeze)
      - Shrinking range over recent bars
      - Shrinking bodies

    Returns:
      - long_score:  compression favoring LONG breakout (based on slope lean)
      - short_score: compression favoring SHORT breakout
    Note: compression itself is directionally ambiguous — direction comes from
    the bias signals (LR slope lean).
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 10:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        squeeze    = g("bb_squeeze_score", 0.5)   # high = compressed
        range_sl5  = g("range_slope_5",    0.0)   # negative = shrinking range
        body_sl5   = g("body_slope_5",     0.0)   # negative = shrinking bodies
        lr_long    = g("lr_align_long",    0.5)   # slope lean for directional bias
        lr_short   = g("lr_align_short",   0.5)
        net_dir_5  = g("net_dir_5",        0.0)

        # Compression magnitude (direction-neutral)
        range_comp = U.sigmoid_score(-range_sl5, center=0.0, steepness=5)
        body_comp  = U.sigmoid_score(-body_sl5,  center=0.0, steepness=5)
        comp_depth = 0.50 * squeeze + 0.30 * range_comp + 0.20 * body_comp

        # Directional bias within compression (small lean tells which way it might break)
        # High compression with bullish lean → long score; bearish lean → short score
        bull_bias = 0.5 + 0.5 * (lr_long - 0.5) * 2.0      # maps [0,1] → [0,1]
        bear_bias = 0.5 + 0.5 * (lr_short - 0.5) * 2.0

        long_score  = comp_depth * bull_bias
        short_score = comp_depth * bear_bias

        label = (
            "STRONG_COMPRESSION" if comp_depth > 0.70 else
            "MODERATE_COMPRESSION" if comp_depth > 0.45 else
            "MILD_COMPRESSION" if comp_depth > 0.25 else
            "NO_COMPRESSION"
        )

        return BehaviorResult(
            long_score=long_score, short_score=short_score,
            evidence=dict(squeeze=squeeze, range_comp=range_comp, comp_depth=comp_depth),
            label=label
        )


# ─── 6. EXPANSION ENGINE ─────────────────────────────────────────────────────

class ExpansionEngine:
    """
    Measures whether the market is breaking free with displacement.

    Expansion signals:
      - Large displacement bar (high range percentile)
      - Full body in the expansion direction (not a wick-heavy fake-out)
      - Range expanding after compression

    Returns directional scores:
      - long_score:  bullish expansion (large bullish bar breaking out)
      - short_score: bearish expansion (large bearish bar breaking down)
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 3:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        disp_pct   = g("disp_pct",        0.5)  # range ATR percentile
        body_r     = g("body_ratio",       0.5)  # body quality
        cdir       = g("candle_dir",       0.0)  # +1=bull, -1=bear
        up_disp    = g("up_disp_score",    0.5)  # bullish bar magnitude percentile
        down_disp  = g("down_disp_score",  0.5)  # bearish bar magnitude percentile
        range_sl5  = g("range_slope_5",    0.0)  # positive = range expanding

        # Prior compression (expansion is most meaningful after compression)
        prior_squeeze = g("bb_squeeze_score", 0.3)

        # Range breakout quality
        is_large_bar = U.sigmoid_score(disp_pct, center=CFG["expansion_disp_pct"], steepness=10)
        has_body     = U.sigmoid_score(body_r,   center=CFG["expansion_body_ratio_min"], steepness=6)
        range_expands= U.sigmoid_score(range_sl5, center=0.0, steepness=4)

        # Bonus for breaking out after compression
        post_compression = prior_squeeze * 0.3

        # ── BULLISH EXPANSION ─────────────────────────────────────────────────
        bull_dir = float(cdir >= 0)
        bull_exp = is_large_bar * has_body * (0.7 + 0.3 * bull_dir)
        bull_exp = bull_exp * (1.0 + post_compression)
        long_score = min(1.0, up_disp * 0.4 + bull_exp * 0.6)

        # ── BEARISH EXPANSION ─────────────────────────────────────────────────
        bear_dir = float(cdir <= 0)
        bear_exp = is_large_bar * has_body * (0.7 + 0.3 * bear_dir)
        bear_exp = bear_exp * (1.0 + post_compression)
        short_score = min(1.0, down_disp * 0.4 + bear_exp * 0.6)

        label = (
            "BULLISH_EXPANSION" if long_score > short_score and long_score > 0.55 else
            "BEARISH_EXPANSION" if short_score > long_score and short_score > 0.55 else
            "NO_EXPANSION" if max(long_score, short_score) < 0.35 else
            "WEAK_EXPANSION"
        )

        return BehaviorResult(
            long_score=long_score, short_score=short_score,
            evidence=dict(disp_pct=disp_pct, body_ratio=body_r, is_large_bar=is_large_bar),
            label=label
        )


# ─── 7. TIMING ENGINE ─────────────────────────────────────────────────────────

class TimingEngine:
    """
    Measures whether the current session time is favorable.

    London open and NY open: highest quality (institutional activity)
    Dead zone: avoid (low liquidity, unpredictable gaps)
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        weight = g("session_weight", 0.5)

        # Timing is direction-neutral — same score for long and short
        return BehaviorResult(
            long_score=weight, short_score=weight,
            evidence=dict(session_weight=weight),
            label=f"SESSION_{df['session_label'].iloc[i] if 'session_label' in df.columns else 'UNKNOWN'}"
        )


# ─── BEHAVIOR BUNDLE ─────────────────────────────────────────────────────────

class BehaviorBundle:
    """
    Runs all behavior engines at once for a given bar.
    Returns a structured dict of all behavior scores.
    """

    def __init__(self):
        self.rejection   = RejectionEngine()
        self.acceptance  = AcceptanceEngine()
        self.momentum    = MomentumEngine()
        self.exhaustion  = ExhaustionEngine()
        self.compression = CompressionEngine()
        self.expansion   = ExpansionEngine()
        self.timing      = TimingEngine()

    def score(self, df: pd.DataFrame, i: int) -> dict:
        rej  = self.rejection.score_bar(df, i)
        acc  = self.acceptance.score_bar(df, i)
        mom  = self.momentum.score_bar(df, i)
        exh  = self.exhaustion.score_bar(df, i)
        comp = self.compression.score_bar(df, i)
        exp_ = self.expansion.score_bar(df, i)
        tim  = self.timing.score_bar(df, i)

        return dict(
            rejection_long    = rej.long_score,
            rejection_short   = rej.short_score,
            rejection_label   = rej.label,

            acceptance_long   = acc.long_score,
            acceptance_short  = acc.short_score,
            acceptance_label  = acc.label,

            momentum_long     = mom.long_score,
            momentum_short    = mom.short_score,
            momentum_label    = mom.label,

            exhaustion_long   = exh.long_score,
            exhaustion_short  = exh.short_score,
            exhaustion_label  = exh.label,

            compression_long  = comp.long_score,
            compression_short = comp.short_score,
            compression_label = comp.label,

            expansion_long    = exp_.long_score,
            expansion_short   = exp_.short_score,
            expansion_label   = exp_.label,

            timing_score      = tim.long_score,   # same for both directions
        )
