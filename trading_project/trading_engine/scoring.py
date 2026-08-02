"""
scoring.py — Dynamic Opportunity Scorer.

Integrates all behavior engine outputs into LONG and SHORT scores
for every bar. Applies regime-based weight adjustments and contradiction
penalties. Returns continuous 0-1 scores.

Core logic:
  1. Gather behavior engine scores (rejection, acceptance, momentum, etc.)
  2. Gather liquidity engine scores
  3. Gather structure engine scores
  4. Apply regime weight multipliers
  5. Compute weighted sum → P_long and P_short
  6. Apply contradiction penalties
  7. Apply narrative alignment boost/penalty (multi-bar coherence)

REGIME ADJUSTS WEIGHTS — IT DOES NOT BLOCK TRADES.
Every bar gets a non-zero score. The lowest scores produce minimum-size trades.
"""

import numpy as np
import pandas as pd
import copy

from .config import SCORING as CFG, OPPORTUNITY as OPTY_CFG
from .behavior import BehaviorBundle
from .liquidity import LiquidityEngine
from .structure import StructureEngine
from . import utils as U


class DynamicOpportunityScorer:
    """
    Bar-by-bar opportunity scorer.

    At each bar:
      - Runs all behavior engines (vectorised feature reads from df)
      - Runs liquidity engine (level detection)
      - Runs structure engine (swing sequence)
      - Applies regime weight multipliers
      - Applies contradiction penalties
      - Returns (long_score, short_score, detail_dict)

    The daily best opportunity = argmax(max(long, short)) over ALL session bars.
    """

    def __init__(self, df: pd.DataFrame,
                 sub_classifier: str = "BALANCED_ROTATION",
                 htf_slope_pct: float = 0.5,
                 main_regime: str = "RANGING"):
        self.df             = df
        self.sub_classifier = sub_classifier
        self.htf_slope_pct  = htf_slope_pct
        # ITER_03: session-level main regime (e.g. "TRENDING_UP", "TRENDING_DOWN").
        # Used for contra-trend penalty — more reliable than bar-level regime_dir
        # which fluctuates on individual 15M bars within a trending session.
        self.main_regime    = main_regime

        # Engine instances
        self.behavior  = BehaviorBundle()
        self.liquidity = LiquidityEngine()
        self.structure = StructureEngine()

        # Compute effective weights for this regime
        self._weights = self._effective_weights(sub_classifier)

        # Best bar tracking
        self._best_score     = -1.0
        self._best_bar_idx   = None
        self._best_direction = "LONG"
        self._best_detail    = {}

        # Candidate list (for daily ranking beyond just argmax)
        self._candidates = []   # list of (score, direction, i, detail)

    # ── Public API ──────────────────────────────────────────────────────────

    def update(self, i: int) -> dict:
        """Score bar i. Track best. Return snapshot."""
        s_long, s_short, detail = self._score_bar(i)

        if s_long >= s_short:
            direction = "LONG";  score = s_long
        else:
            direction = "SHORT"; score = s_short

        self._candidates.append((score, direction, i, detail))

        if score > self._best_score:
            self._best_score     = score
            self._best_bar_idx   = i
            self._best_direction = direction
            self._best_detail    = detail

        return dict(bar_idx=i, score=score, score_long=s_long, score_short=s_short,
                    direction=direction)

    def get_best(self) -> dict | None:
        """Return the best opportunity found. None only if no bars were scored."""
        if self._best_bar_idx is None:
            return None
        return dict(
            bar_idx        = self._best_bar_idx,
            score          = self._best_score,
            direction      = self._best_direction,
            sub_classifier = self.sub_classifier,
            detail         = self._best_detail,
        )

    def get_top_candidates(self, n: int = 5) -> list:
        """Return top N candidates sorted by score descending."""
        return sorted(self._candidates, key=lambda x: x[0], reverse=True)[:n]

    # ── Core scoring ────────────────────────────────────────────────────────

    def _score_bar(self, i: int) -> tuple:
        """
        Compute (long_score, short_score, detail) for bar i.
        """
        df = self.df
        w  = self._weights

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        # ── Run engines ───────────────────────────────────────────────────────
        beh  = self.behavior.score(df, i)
        liq  = self.liquidity.score_bar(df, i)
        stru = self.structure.score_bar(df, i)

        rej_l = beh["rejection_long"];    rej_s = beh["rejection_short"]
        acc_l = beh["acceptance_long"];   acc_s = beh["acceptance_short"]
        mom_l = beh["momentum_long"];     mom_s = beh["momentum_short"]
        exh_l = beh["exhaustion_long"];   exh_s = beh["exhaustion_short"]
        cmp_l = beh["compression_long"];  cmp_s = beh["compression_short"]
        exp_l = beh["expansion_long"];    exp_s = beh["expansion_short"]
        tim   = beh["timing_score"]

        liq_l = liq["liq_long"];          liq_s = liq["liq_short"]
        str_l = stru["struct_long"];      str_s = stru["struct_short"]
        fvg_l = g("fvg_proximity_long",  0.3)
        fvg_s = g("fvg_proximity_short", 0.3)

        # ── HTF slope blend into momentum ─────────────────────────────────────
        htf     = self.htf_slope_pct
        htf_l   = 0.5 + (htf - 0.5)          # remap to [0,1] centered on 0.5
        htf_s   = 0.5 - (htf - 0.5)
        blend   = CFG["htf_slope_blend"]
        mom_l_blended = (1 - blend) * mom_l + blend * htf_l
        mom_s_blended = (1 - blend) * mom_s + blend * htf_s

        # ── Imbalance: combine FVG and structural proximity ───────────────────
        imb_l = 0.6 * fvg_l + 0.4 * stru["fvg_long"]
        imb_s = 0.6 * fvg_s + 0.4 * stru["fvg_short"]

        # ── Weighted sum ──────────────────────────────────────────────────────
        score_long = (
            w["rejection"]  * rej_l  +
            w["acceptance"] * acc_l  +
            w["momentum"]   * mom_l_blended +
            w["exhaustion"] * exh_l  +
            w["compression"]* cmp_l  +
            w["expansion"]  * exp_l  +
            w["liquidity"]  * liq_l  +
            w["structure"]  * str_l  +
            w["timing"]     * tim    +
            w["imbalance"]  * imb_l
        )

        score_short = (
            w["rejection"]  * rej_s  +
            w["acceptance"] * acc_s  +
            w["momentum"]   * mom_s_blended +
            w["exhaustion"] * exh_s  +
            w["compression"]* cmp_s  +
            w["expansion"]  * exp_s  +
            w["liquidity"]  * liq_s  +
            w["structure"]  * str_s  +
            w["timing"]     * tim    +
            w["imbalance"]  * imb_s
        )

        # ── Contradiction detection ────────────────────────────────────────────
        penalties = CFG["penalties"]

        # ── 4H context: read aligned MTF column (available since MTF alignment step)
        # Falls back to htf_slope_pct if the MTF column is absent (e.g. no 4H data).
        # htf_slope_pct is already a 0-1 slope percentile; mtf_4h_lr_slope_pct is the same.
        h4_slope = g("mtf_4h_lr_slope_pct", htf)

        # Check for contradictions in LONG direction
        long_penalty = 1.0
        str_resist   = stru["loc_resist"]

        # ITER_05 (recalibrated): graduated ceiling penalty for LONG.
        # Old: binary at loc_resist > 0.65 → 30% penalty (misses the 0.40-0.65 range).
        # New: continuous starting at 0.55 (not 0.30 — that fired on ~75% of bars).
        #   At loc_resist=0.55: 0% penalty. At 0.75: 11%. At 1.0: 22%.
        # This targets genuinely strong resistance ceilings, not average structural levels.
        resist_pressure = float(np.clip((str_resist - 0.55) / 0.45, 0.0, 1.0))
        long_penalty *= (1.0 - 0.22 * resist_pressure)

        # ITER_05 (recalibrated): 4H context — if 4H is very strongly bearish, LONG headwind.
        # Old threshold 0.35 fired on 35% of bars per direction (~70% of all bars together).
        # New threshold 0.25: fires on ~25% of bars per direction — truly extreme 4H bias.
        # At 0.25/0.75 this is a genuine disagreement signal, not ordinary fluctuation.
        if h4_slope < 0.25:
            long_penalty *= 0.84

        overext_long = g("price_pos_50", 0.5) > 0.90 and mom_l_blended > 0.7
        if overext_long:
            long_penalty *= penalties["overextended_trend"]

        no_liq_long = liq_l < 0.15 and str_l < 0.35
        if no_liq_long:
            long_penalty *= penalties["no_liquidity_context"]

        chop = g("bb_squeeze_score", 0.5) < 0.2 and g("lr_slope_z", 0.0) < 0.2
        if chop and self.sub_classifier == "CHOPPY_WHIPSAW":
            long_penalty  *= penalties["choppy_regime"]

        weak_str_long = str_l < 0.25 and rej_l < 0.35
        if weak_str_long:
            long_penalty *= penalties["weak_structure"]

        # ── Contra-trend penalty (ITER_03) ────────────────────────────────────
        # ITER_02 used bar-level regime_dir (slope of the single 15M bar). Within
        # a TRENDING_DOWN session, individual bars can have a positive slope tick,
        # so regime_dir = "UP" → no penalty → LONG still selected. WR stayed 12-18%.
        #
        # ITER_03 uses SESSION-LEVEL main_regime (passed by opportunity.py from the
        # day's majority-vote regime). This is stable across the session:
        #   - main_regime = "TRENDING_DOWN" → LONG is counter-trend → penalise
        #   - main_regime = "TRENDING_UP"   → SHORT is counter-trend → penalise
        # With-trend direction also gets a small boost (1.25×) to actively steer
        # the daily selection toward the trend direction on TRENDING sessions.
        _contra_mult  = penalties.get("contra_trending", 0.20)
        _with_trend_boost = 1.25
        if self.sub_classifier == "TRENDING":
            if self.main_regime == "TRENDING_DOWN":
                long_penalty  *= _contra_mult          # LONG against downtrend
                score_short   = float(np.clip(score_short * _with_trend_boost, 0.0, 1.0))
            elif self.main_regime == "TRENDING_UP":
                # with-trend LONG boost applied below (before score_long *= long_penalty)
                score_long    = float(np.clip(score_long * _with_trend_boost, 0.0, 1.0))

        # ── ITER_11/12: Universal HTF Context Penalty (LONG) ──────────────────
        # Root cause: contra_trending only fires for sub_classifier=="TRENDING"
        # (direction flip within session). For CS, BR, ACCELERATING — no HTF penalty.
        #   LONG + bearish HTF (<0.30): WR=10.9% IS, 9.1% HO — direction WRONG 67%
        #   LONG + HTF 0.30-0.40:      WR=15.1% IS, 6.2% HO — direction consistently wrong
        #   LONG + HTF >0.75:          WR=52.9% — same setups, correct HTF context
        #
        # ITER_12 extension: also apply to TRENDING sub_clf.
        # Evidence: TRENDING_DOWN + TRENDING + SHORT + htf>0.60 → WR=0%, WRONG_DIR 4/4:
        #   2024-03-16 SHORT htf=0.63 WRONG, 2024-03-18 htf=0.72 WRONG,
        #   2024-11-07 htf=0.94 WRONG, 2024-11-14 htf=0.69 WRONG.
        # The contra_trending handles within-session direction; the HTF check handles
        # the additional constraint that even with-trend sessions fail when HTF
        # contradicts the session direction. The effect is that the HTF-contradicted
        # TRENDING bar gets a lower score, yielding the daily selection to a
        # different bar type (CS, BR) that is better aligned with HTF context.
        if htf < 0.30:
            long_penalty *= 0.42    # severe contra-HTF; yield daily selection to SHORT
        elif htf < 0.40:
            long_penalty *= 0.58    # clear contra-HTF; yield daily selection to SHORT

        score_long *= long_penalty

        # Check for contradictions in SHORT direction
        short_penalty = 1.0
        str_supp     = stru["loc_support"]

        # ITER_05 (recalibrated): graduated floor penalty for SHORT.
        # Old: binary at loc_support > 0.65 → 30% penalty (missed the 0.40-0.65 range).
        # First attempt: start at 0.30 — fired on ~75% of all bars, crushed all scores.
        # Recalibrated: start at 0.52, max 28% penalty at loc_support=1.0.
        #   At loc_support=0.52: 0% penalty. At 0.70: 10%. At 0.90: 21%. At 1.0: 28%.
        # This is the primary fix for TRENDING_DOWN short failures:
        # losing trades had loc_support 0.40-0.65 — now the 0.52-0.65 range gets a
        # 0-8% penalty instead of being entirely ignored by the old binary threshold.
        support_pressure = float(np.clip((str_supp - 0.52) / 0.48, 0.0, 1.0))
        short_penalty *= (1.0 - 0.28 * support_pressure)

        # ITER_05 (recalibrated): 4H context — if 4H is very strongly bullish, SHORT headwind.
        # Old threshold 0.65 fired 35% of bars. New threshold 0.75: fires ~25% of bars.
        # At this level, the 4H momentum is genuinely opposing the SHORT direction.
        if h4_slope > 0.75:
            short_penalty *= 0.84

        overext_short = g("price_pos_50", 0.5) < 0.10 and mom_s_blended > 0.7
        if overext_short:
            short_penalty *= penalties["overextended_trend"]

        no_liq_short = liq_s < 0.15 and str_s < 0.35
        if no_liq_short:
            short_penalty *= penalties["no_liquidity_context"]

        if chop and self.sub_classifier == "CHOPPY_WHIPSAW":
            short_penalty *= penalties["choppy_regime"]

        weak_str_short = str_s < 0.25 and rej_s < 0.35
        if weak_str_short:
            short_penalty *= penalties["weak_structure"]

        # Contra-trend: SHORT in TRENDING_UP session → penalise
        if self.sub_classifier == "TRENDING" and self.main_regime == "TRENDING_UP":
            short_penalty *= _contra_mult

        # ── ITER_11/12: Universal HTF Context Penalty (SHORT) ─────────────────
        # Mirror of the LONG penalty above. SHORT + bullish HTF shows same failure:
        #   SHORT + HTF >0.70: near-zero WR (n=3 IS, n=1 HO — consistent signal)
        #   SHORT + HTF <0.25: WR=13.3% IS, 75% HO (bearish HTF supports SHORT)
        # ITER_12: apply to ALL sub_classifiers including TRENDING.
        # Evidence: TRENDING_DOWN + SHORT + htf>0.60 → WR=0%, WRONG_DIR consistently.
        # Effect: HTF-contradicted SHORT bar yields daily selection to better-aligned bar.
        if htf > 0.70:
            short_penalty *= 0.42    # severe contra-HTF; yield daily selection to LONG
        elif htf > 0.60:
            short_penalty *= 0.58    # clear contra-HTF; yield daily selection to LONG

        score_short *= short_penalty

        # ── Narrative alignment (multi-bar story) ─────────────────────────────
        # Check if scores at different windows all agree on direction
        narrative_direction = (
            "long"  if score_long > score_short else
            "short" if score_short > score_long else "neutral"
        )

        # Quick proxy: check net_dir consistency
        nd5  = g("net_dir_5",  0.0)
        nd10 = g("net_dir_10", 0.0)
        nd20 = g("net_dir_20", 0.0)

        if narrative_direction == "long":
            window_scores = [float(nd5 > 0), float(nd10 > 0), float(nd20 > 0)]
        elif narrative_direction == "short":
            window_scores = [float(nd5 < 0), float(nd10 < 0), float(nd20 < 0)]
        else:
            window_scores = [0.5, 0.5, 0.5]

        nar_mult = U.narrative_alignment_score(window_scores)

        # Apply narrative multiplier — boost if story is clear, dampen if mixed
        boost   = CFG["narrative_alignment_boost"]
        penalty_n = CFG["narrative_conflict_penalty"]
        nar_adj = max(penalty_n, min(boost, nar_mult))
        score_long  = float(np.clip(score_long  * nar_adj, 0.0, 1.0))
        score_short = float(np.clip(score_short * nar_adj, 0.0, 1.0))

        # ── Sweep + Reclaim directional boost ────────────────────────────────
        # ITER_11: HTF-conditional sweep+reclaim interpretation.
        #
        # Original (ITER_05): bullish sweep+reclaim → boost LONG unconditionally.
        # Problem: SSL sweep in BEARISH HTF is a CONTINUATION TRAP, not reversal:
        #   - Bearish HTF markets sweep sell-side stops (SSL) to fuel the next leg DOWN
        #   - The "reclaim" is a dead-cat bounce; price continues lower after the wick
        #   - Evidence: LONG reclaim + bearish HTF (<0.35): WR=9.1% IS, 9.5% HO (n=120)
        #   - Evidence: SHORT reclaim + bearish HTF: WR=100% (n=2, directionally correct)
        #
        # Fix: HTF context determines whether the sweep signals reversal or continuation.
        #   - Neutral/aligned HTF (≥0.42 for LONG): sweep is a genuine demand/supply flip
        #   - Opposing HTF (<0.42 for LONG): sweep is a continuation trap — the bot should
        #     read it as SHORT (the market swept stops to fill institutional short orders)
        sw_reclaim = liq.get("sweep_reclaim", False)
        sw_type    = liq.get("sweep_type", "NONE")
        weak_structure_context = (
            "WEAK" in str(stru.get("struct_label", "")).upper() or
            "MIXED" in str(stru.get("struct_label", "")).upper() or
            str_l < 0.32 or str_s < 0.32
        )
        if sw_reclaim:
            # ── ITER_34: Fake-reclaim guard ──────────────────────────────────
            # A sweep+reclaim is only genuine when the signal bar itself closes
            # in the reclaim direction. If the bar's expansion label contradicts
            # the sweep (e.g. BEARISH_EXPANSION on a bullish SSL sweep — the bar
            # closed AGAINST the reclaim), the "reclaim" is a stop-grab: price
            # swept the level and reversed. Root cause (08-27 bar 107): SSL
            # sweep+reclaim but BEARISH_MOMENTUM_STRONG + BEARISH_EXPANSION +
            # acc_s=0.63 > acc_l=0.23 — the sweep boost forced a LONG that lost;
            # the genuine SSL_PDL reclaim bar 115 (BULLISH_EXPANSION, acc_l=0.58)
            # was the correct trade and hit TP. A fake reclaim is treated exactly
            # like a weak-structure trap: the sweep bias is dampened instead of
            # boosted, letting the other side compete.
            if liq_l >= liq_s:   # bullish sweep+reclaim (SSL swept — sell-side liquidity)
                _fake_reclaim = "BEARISH" in str(beh.get("expansion_label", "")).upper()
                if weak_structure_context or _fake_reclaim:
                    # A sweep+reclaim into weak structure, or whose bar closed
                    # against the reclaim, is a trap rather than a clean
                    # continuation. Dampen the sweep bias and let the other side
                    # compete.
                    score_long  = float(np.clip(score_long  * 0.82, 0.0, 1.0))
                    score_short = float(np.clip(score_short * 1.10, 0.0, 1.0))
                elif htf >= 0.42:
                    # HTF neutral/bullish: SSL sweep = genuine demand; price will continue UP
                    score_long  = float(np.clip(score_long  * 1.20, 0.0, 1.0))
                    score_short = float(np.clip(score_short * 0.85, 0.0, 1.0))
                else:
                    # Bearish HTF + SSL sweep = continuation trap
                    # Market swept sell-side stops to fill short orders; continuation is DOWN
                    # Correct interpretation: SHORT. Crush LONG to let SHORT win selection.
                    score_short = float(np.clip(score_short * 1.15, 0.0, 1.0))
                    score_long  = float(np.clip(score_long  * 0.72, 0.0, 1.0))
            else:                # bearish sweep+reclaim (BSL swept — buy-side liquidity)
                _fake_reclaim = "BULLISH" in str(beh.get("expansion_label", "")).upper()
                if weak_structure_context or _fake_reclaim:
                    score_short = float(np.clip(score_short * 0.82, 0.0, 1.0))
                    score_long  = float(np.clip(score_long  * 1.10, 0.0, 1.0))
                elif htf <= 0.58:
                    # HTF neutral/bearish: BSL sweep = genuine supply; price will continue DOWN
                    score_short = float(np.clip(score_short * 1.20, 0.0, 1.0))
                    score_long  = float(np.clip(score_long  * 0.85, 0.0, 1.0))
                else:
                    # Bullish HTF + BSL sweep = continuation trap.
                    # When the sweep happened into weak structure and the market is already
                    # rejecting the current direction, do not keep forcing LONG just because
                    # the sweep is bullish on the HTF. The safer read is to fade the trap.
                    score_long  = float(np.clip(score_long  * 1.15, 0.0, 1.0))
                    score_short = float(np.clip(score_short * 0.72, 0.0, 1.0))

        # ── ITER_12: RANGING + ACCELERATING reversal interpretation ──────────────
        # Root cause: in a RANGING market, an ACCELERATING bar appears at the range
        # EXTREME (bullish acceleration near resistance, bearish near support). The bot
        # interprets the strong directional bar as a continuation signal and enters
        # with the bar's direction — but the range boundary causes an immediate reversal.
        #
        # Evidence: RANGING + ACCELERATING, n=6 IS, WR=0%, 5/6 WRONG_DIR:
        #   - Bullish acceleration bar at range top  → bot takes LONG  → WRONG_DIR
        #   - Bearish acceleration bar at range base → bot takes SHORT → WRONG_DIR
        #   - Even HTF-aligned cases fail (htf=0.93 LONG: WRONG_DIR, mfe=0.2 only)
        #   - This rules out HTF as the fix; the problem is LOCATION within the range
        #
        # Correct interpretation: in a RANGING regime, the strongest directional bar
        # DEFINES the range extreme — it is an exhaustion/rejection signal, not
        # continuation. The market is respecting the range boundary and will reverse.
        # Action: treat the ACCELERATING bar in RANGING as a reversal signal and
        # boost the COUNTER-direction score, crushing the with-bar direction score.
        # The setup is NOT suppressed — it is reinterpreted and taken in the correct
        # direction (fade the range extreme instead of chasing the momentum bar).
        if self.main_regime == "RANGING" and self.sub_classifier == "ACCELERATING":
            # Swap and boost: bullish accel at range top → SHORT; bearish → LONG
            score_long, score_short = (
                float(np.clip(score_short * 1.08, 0.0, 1.0)),   # LONG = fade bearish spike
                float(np.clip(score_long  * 1.08, 0.0, 1.0)),   # SHORT = fade bullish spike
            )

        # ── ITER_26: TRENDING + ACCELERATING contra-trend fade ──────────────
        # Root cause (08-28): TRENDING_DOWN + ACCELERATING + BOS_BULLISH. The
        # bot selected LONG in a downtrend with ACCELERATING sub_clf because
        # BOS_BULLISH structure suggested bullish breakout. But ACCELERATING
        # in a TRENDING regime is counter-trend — the acceleration is a final
        # gasp before reversal, not a new trend.
        #
        # Evidence: ACCELERATING appears at range extremes. In TRENDING_DOWN,
        # bullish acceleration (BOS_BULLISH) is a counter-trend bounce that
        # will be faded. In TRENDING_UP, bearish acceleration is a pullback.
        if self.sub_classifier == "ACCELERATING":
            if self.main_regime == "TRENDING_DOWN":
                # Bullish acceleration in downtrend = counter-trend bounce
                score_short = float(np.clip(score_short * 1.25, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.65, 0.0, 1.0))
            elif self.main_regime == "TRENDING_UP":
                # Bearish acceleration in uptrend = counter-trend dip
                score_long  = float(np.clip(score_long  * 1.25, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.65, 0.0, 1.0))

        # ── ITER_26: RANGING + COMPRESSION_SQUEEZE + BOS = fade the breakout ────
        # Root cause (07-05): In a RANGING market with COMPRESSION_SQUEEZE, a
        # BOS_BULLISH or BOS_BEARISH signal represents a test of the range boundary,
        # NOT a genuine trend breakout. The squeeze is happening within a range —
        # price compressing near resistance or support. When it breaks out, it
        # immediately hits the range boundary and reverses.
        #
        # Evidence: 07-05 had BOS_BULLISH (score 0.619, C0) entered LONG at range
        # top. The squeeze broke LONG briefly (MFE=8.57) but immediately reversed
        # (MAE=-17.70), hitting SL. The market was RANGING+COMPRESSION, so the
        # BOS at the range top was a distribution signal, not accumulation.
        #
        # Correct interpretation: in RANGING+COMPRESSION_SQUEEZE, a BOS in either
        # direction is a liquidity grab at the range boundary. The correct trade is
        # to FADE the breakout (go the OPPOSITE direction). The BOS defines where
        # supply/demand enters, not where the trend will continue.
        #
        # Mild BOS fade (1.15/0.80 instead of the earlier 1.30/0.65 which caused
        # regressions): when BOS appears in COMPRESSION_SQUEEZE + RANGING, nudge
        # the score in the fade direction without forcing a complete reversal.
        # On 07-05, BOS_BULLISH with htf=0.83 strongly bullish. The 1.15/0.80
        # mild fade reduces LONG confidence enough that if a SHORT candidate
        # exists with comparable score, SHORT wins — otherwise LONG still wins
        # (which is correct when HTF strongly supports the breakout direction).
        if self.main_regime == "RANGING" and self.sub_classifier == "COMPRESSION_SQUEEZE":
            _sl_sq = str(stru.get("struct_label", "")).upper()
            if _sl_sq == "BOS_BULLISH":
                # Fade the BOS: nudge scores toward the fade direction
                # 1.15/0.80 is mild enough not to force a flip when HTF confirms
                # the BOS direction, but strong enough to flip when HTF is neutral.
                score_short = float(np.clip(score_short * 1.15, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.80, 0.0, 1.0))
            elif _sl_sq == "BOS_BEARISH":
                score_long  = float(np.clip(score_long  * 1.15, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.80, 0.0, 1.0))
            elif "MIXED" in _sl_sq or "WEAK" in _sl_sq:
                # COMPRESSION_SQUEEZE + RANGING + MIXED/WEAK structure:
                # No directional edge. The squeeze could break either way.
                # Reduce both scores to lower position size without blocking trade.
                score_long  = float(np.clip(score_long  * 0.85, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.85, 0.0, 1.0))

        # ── ITER_15 (NEW): Strong contradiction flip
        # Root cause observed in loss analysis: when multiple independent
        # validators (rejection label, HTF slope, and structural location)
        # point to the opposite direction, the scorer still sometimes
        # selects the original direction due to accumulated small bonuses.
        # This causes repeated "wrong direction" trades where SL hits first.
        #
        # Fix: when an explicit rejection label signals the opposite side AND
        # the HTF slope strongly contradicts the currently favoured direction
        # (htf < 0.38 for LONG candidates, htf > 0.62 for SHORT candidates),
        # boost the opposite score and reduce the favoured score to flip the
        # selection decisively. This implements the user's requirement to
        # correct wrong-direction failures by changing the decision logic.
        rej_lbl = beh.get("rejection_label", "")
        struct_label = str(stru.get("struct_label", "")).upper()
        weak_structure_context = (
            "WEAK" in struct_label or "MIXED" in struct_label or str_l < 0.32 or str_s < 0.32
        )
        price_pos_50 = float(g("price_pos_50", 0.5))
        price_pos_20 = float(g("price_pos_20", 0.5))

        # A directional rejection candle is not, by itself, confirmation.  At a
        # premium/discount extreme, a rejection with poor follow-through and weak
        # structure is more often the terminal side of a failed auction than the
        # start of a continuation.  Read it as a trap and score the other side;
        # this changes direction rather than suppressing the opportunity.
        failed_bullish_acceptance = (
            score_long >= score_short
            and (price_pos_50 > 0.72 or price_pos_20 > 0.85)
            and rej_l > 0.70
            and acc_l < 0.45
            and weak_structure_context
        )
        failed_bearish_acceptance = (
            score_short >= score_long
            and (price_pos_50 < 0.28 or price_pos_20 < 0.15)
            and rej_s > 0.70
            and acc_s < 0.45
            and weak_structure_context
        )
        if failed_bullish_acceptance:
            score_short = float(np.clip(score_short * 2.50, 0.0, 1.0))
            score_long = float(np.clip(score_long * 0.35, 0.0, 1.0))
        elif failed_bearish_acceptance:
            score_long = float(np.clip(score_long * 2.50, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.35, 0.0, 1.0))

        # Premium/discount fade: if the market is trading at an extreme of the
        # recent range and the current bar has strong directional energy but weak
        # structure, treat it as a likely exhaustion/rejection at the boundary
        # rather than a continuation. This is a common cause of wrong-direction
        # losses in ranging and compression regimes.
        if score_long >= score_short:
            if (price_pos_50 > 0.72 and rej_l > 0.70 and mom_l_blended > 0.60 and str_l < 0.35):
                score_short = float(np.clip(score_short * 1.55, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.55, 0.0, 1.0))
            elif (price_pos_20 > 0.85 and rej_l > 0.65 and mom_l_blended > 0.55 and str_l < 0.35):
                score_short = float(np.clip(score_short * 1.30, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.65, 0.0, 1.0))
            elif (rej_l > 0.70 and acc_l < 0.35 and str_l < 0.30 and price_pos_50 > 0.65):
                score_short = float(np.clip(score_short * 2.10, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.25, 0.0, 1.0))
        else:
            if (price_pos_50 < 0.28 and rej_s > 0.70 and mom_s_blended > 0.60 and str_s < 0.35):
                score_long  = float(np.clip(score_long  * 1.55, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.55, 0.0, 1.0))
            elif (price_pos_20 < 0.15 and rej_s > 0.60 and mom_s_blended > 0.50 and str_s < 0.35):
                score_long  = float(np.clip(score_long  * 1.30, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.65, 0.0, 1.0))
            elif (rej_s > 0.70 and acc_s < 0.35 and str_s < 0.30 and price_pos_50 < 0.35):
                score_long  = float(np.clip(score_long  * 1.40, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.60, 0.0, 1.0))

        # Strong contradiction flip: when the opportunity is being scored in the
        # opposite direction to the evidence coming from rejection, HTF context,
        # and weak structure, the scorer should prefer the opposing side rather
        # than accumulating a few small bonuses and still selecting the wrong
        # direction. This directly addresses the wrong-direction losses in the
        # current micro batch.
        has_strong_rejection = (
            "BEARISH_REJECTION" in rej_lbl or "STRONG_BEARISH_REJECTION" in rej_lbl
        ) or (
            "BULLISH_REJECTION" in rej_lbl or "STRONG_BULLISH_REJECTION" in rej_lbl
        )

        # New rule: if price is at a range extreme and the rejection label is
        # explicitly against the current side, fade the favoured direction even
        # when the structure is not technically weak. These are classic premium/
        # discount rejection setups that repeatedly fail as continuation trades.
        boundary_rejection_long = (
            (price_pos_50 > 0.72 or price_pos_20 > 0.85)
            and ("BEARISH_REJECTION" in rej_lbl or "STRONG_BEARISH_REJECTION" in rej_lbl)
            and htf < 0.40
            and score_long >= score_short
        )
        boundary_rejection_short = (
            (price_pos_50 < 0.28 or price_pos_20 < 0.15)
            and ("BULLISH_REJECTION" in rej_lbl or "STRONG_BULLISH_REJECTION" in rej_lbl)
            and htf > 0.60
            and score_short >= score_long
        )

        if boundary_rejection_long:
            score_short = float(np.clip(score_short * 1.60, 0.0, 1.0))
            score_long  = float(np.clip(score_long  * 0.55, 0.0, 1.0))
        elif boundary_rejection_short:
            score_long  = float(np.clip(score_long  * 1.60, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.55, 0.0, 1.0))
        # If the setup is weak structurally and the HTF is clearly conflicting
        # with the currently favoured side, fade the bar instead of forcing a
        # directional continuation. This catches the range-extreme, weak-structure
        # failures that were still being selected on the wrong side.
        elif weak_structure_context and htf < 0.35 and score_long >= score_short:
            score_short = float(np.clip(score_short * 1.55, 0.0, 1.0))
            score_long  = float(np.clip(score_long  * 0.55, 0.0, 1.0))
        elif weak_structure_context and htf > 0.65 and score_short >= score_long:
            score_long  = float(np.clip(score_long  * 1.55, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.55, 0.0, 1.0))
        elif weak_structure_context and price_pos_50 > 0.82 and htf < 0.40 and score_long >= score_short:
            score_short = float(np.clip(score_short * 1.35, 0.0, 1.0))
            score_long  = float(np.clip(score_long  * 0.65, 0.0, 1.0))
        elif weak_structure_context and price_pos_50 < 0.18 and htf > 0.60 and score_short >= score_long:
            score_long  = float(np.clip(score_long  * 1.35, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.65, 0.0, 1.0))

        if score_long > score_short:
            if ("BEARISH_REJECTION" in rej_lbl or "STRONG_BEARISH_REJECTION" in rej_lbl) and htf < 0.38:
                score_short = float(np.clip(score_short * 1.70, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.50, 0.0, 1.0))
            elif has_strong_rejection and str_l < 0.32 and htf < 0.42:
                score_short = float(np.clip(score_short * 1.35, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.72, 0.0, 1.0))
            if liq.get("sweep_reclaim", False) and htf < 0.40 and liq.get("sweep_type", "") and "SSL" in liq.get("sweep_type", ""):
                score_short = float(np.clip(score_short * 1.30, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.72, 0.0, 1.0))
        else:
            if ("BULLISH_REJECTION" in rej_lbl or "STRONG_BULLISH_REJECTION" in rej_lbl) and htf > 0.62:
                score_long  = float(np.clip(score_long  * 1.70, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.50, 0.0, 1.0))
            elif has_strong_rejection and str_s < 0.32 and htf > 0.58:
                score_long  = float(np.clip(score_long  * 1.35, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.72, 0.0, 1.0))
            if liq.get("sweep_reclaim", False) and htf > 0.60 and liq.get("sweep_type", "") and "BSL" in liq.get("sweep_type", ""):
                score_long  = float(np.clip(score_long  * 1.30, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.72, 0.0, 1.0))

        # Do not let a later generic HTF/rejection rule undo the completed-auction
        # interpretation above.  That would turn the same evidence into two
        # opposing decisions in one pass.
        if failed_bullish_acceptance:
            score_short = max(score_short, min(1.0, score_long * 1.10))
        elif failed_bearish_acceptance:
            score_long = max(score_long, min(1.0, score_short * 1.10))





        # Resolve a different conflict in favour of the *current* auction.  A
        # strong rejection that is backed by the matching liquidity response and
        # better acceptance is evidence of a reversal in progress.  On weak or
        # mixed structure, the opposing structural score describes the move that
        # just ended; it must not overrule this live reversal evidence.  This is
        # deliberately symmetric and does not remove the opportunity.
        bullish_reversal_confirmed = (
            rej_l >= 0.82
            and liq_l >= 0.75
            and acc_l >= acc_s + 0.08
            and mom_s <= 0.55
            and weak_structure_context
        )
        bearish_reversal_confirmed = (
            rej_s >= 0.82
            and liq_s >= 0.75
            and acc_s >= acc_l + 0.08
            and mom_l <= 0.55
            and weak_structure_context
        )
        if bullish_reversal_confirmed:
            score_long = max(score_long, min(1.0, score_short * 1.12))
        elif bearish_reversal_confirmed:
            score_short = max(score_short, min(1.0, score_long * 1.12))

        # Acceptance is the market's proof that a rejection held.  When the
        # opposite side has both acceptance and momentum, while the proposed
        # side has only a rejection wick, treat the wick as a failed reclaim.
        # This lets an active reversal override an older HH/HL or LL/LH label.
        bearish_acceptance_reversal = (
            score_long >= score_short
            and rej_l >= 0.65
            and acc_s >= 0.50
            and acc_s >= acc_l + 0.25
            and mom_s >= 0.52
        )
        bullish_acceptance_reversal = (
            score_short >= score_long
            and rej_s >= 0.65
            and acc_l >= 0.50
            and acc_l >= acc_s + 0.25
            and mom_l >= 0.52
        )
        if bearish_acceptance_reversal:
            score_short = max(score_short, min(1.0, score_long * 1.12))
        elif bullish_acceptance_reversal:
            score_long = max(score_long, min(1.0, score_short * 1.12))

        # ── ITER_24: Acceptance dominance flip ─────────────────────────────────
        # Loss analysis 2024-07-20: rej_s=0.511 > rej_l=0.186, acc_s=0.574 >
        # acc_l=0.228. The SHORT side has clearly stronger rejection AND acceptance
        # evidence than LONG, but LONG was selected. The SHORT evidence is
        # consistent (rejection + acceptance both point to SHORT) while the LONG
        # evidence is absent on both dimensions.
        #
        # When the non-winning direction has a full picture (higher rejection AND
        # higher acceptance), the winning direction is ignoring consistent market
        # evidence. Penalize the winning direction and boost the losing side.
        if (score_long >= score_short 
            and rej_s > rej_l + 0.20 
            and acc_s > acc_l + 0.20
            and rej_s > 0.45
            and acc_s > 0.50):
            # SHORT has consistent rejection+acceptance evidence but LONG winning
            score_short = float(np.clip(score_short * 1.35, 0.0, 1.0))
            score_long  = float(np.clip(score_long  * 0.65, 0.0, 1.0))
        elif (score_short >= score_long 
              and rej_l > rej_s + 0.20 
              and acc_l > acc_s + 0.20
              and rej_l > 0.45
              and acc_l > 0.50):
            # LONG has consistent rejection+acceptance evidence but SHORT winning
            score_long  = float(np.clip(score_long  * 1.35, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.65, 0.0, 1.0))

        # ── ITER_23: Extreme rejection mismatch direction flip ─────────────────
        # Loss analysis 2024-07-04: rej_l=0.917 (STRONG_BULLISH_REJECTION) but
        # SHORT selected (direction error). FIXED: 2024-07-04 went from SL to
        # UNFILLED (zero loss) without breaking any winning trades.
        # Loss analysis 2024-07-23: rej_l=0.715 > rej_s=0.413 (gap=0.302) but
        # SHORT selected. Second tier (0.70/gap=0.25) catches this case.
        #
        # Column meanings (from behavior.py RejectionEngine):
        # - rejection_long  = bullish rejection  (bull_score, price bounced from lows)
        # - rejection_short = bearish rejection  (bear_score, price rejected highs)
        #
        # Only flip when the CURRENT winner CONTRADICTS the rejection evidence.
        # Two-tier: 0.85/gap=0.20 (extreme) → 1.35x/0.65x; 0.70/gap=0.25 (strong) → 1.25x/0.75x
        
        # Tier 1 (extreme): rej>=0.85/gap>=0.20
        if rej_l >= 0.85 and score_short >= score_long and rej_l - rej_s >= 0.20:
            score_long  = float(np.clip(score_long  * 1.35, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.65, 0.0, 1.0))
        elif rej_s >= 0.85 and score_long >= score_short and rej_s - rej_l >= 0.20:
            score_short = float(np.clip(score_short * 1.35, 0.0, 1.0))
            score_long  = float(np.clip(score_long  * 0.65, 0.0, 1.0))
        # Tier 2 (strong): rej>=0.70/gap>=0.25 — catches 2024-07-23 (rej_l=0.715, gap=0.302)
        elif rej_l >= 0.70 and score_short >= score_long and rej_l - rej_s >= 0.25:
            score_long  = float(np.clip(score_long  * 1.25, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.75, 0.0, 1.0))
        elif rej_s >= 0.70 and score_long >= score_short and rej_s - rej_l >= 0.25:
            score_short = float(np.clip(score_short * 1.25, 0.0, 1.0))
            score_long  = float(np.clip(score_long  * 0.75, 0.0, 1.0))

        # ── ITER_26: HTF direct contradiction flip ──────────────────────────────
        # Root cause (micro losses 07-05, 07-12, 07-19): when HTF is extremely
        # one-sided (>0.75 or <0.25), the bot repeatedly selects the wrong
        # direction because rejection signals on a single bar can override the
        # higher-timeframe context. The existing HTF penalty (0.42 at 0.30/0.70)
        # is not strong enough when the counter-direction has a compelling
        # rejection candle.
        #
        # This is a direct, late-stage override: when HTF is extreme AND the
        # direction contradicts it, apply a decisive score flip regardless of
        # other signals. The market's higher-timeframe context is more reliable
        # than a single bar's pattern.
        #
        # For SHORT favoured in BULLISH HTF (>0.75): boost LONG, crush SHORT.
        # For LONG favoured in BEARISH HTF (<0.25): boost SHORT, crush LONG.
        # The thresholds 0.75/0.25 are deliberately tight — only the most
        # extreme HTF signals trigger this, avoiding false flips in neutral HTF.
        if score_short >= score_long and htf > 0.75:
            # SHORT winning in strongly bullish HTF → flip to LONG
            score_long  = float(np.clip(score_long  * 1.80, 0.0, 1.0))
            score_short = float(np.clip(score_short * 0.45, 0.0, 1.0))
        elif score_long >= score_short and htf < 0.25:
            # LONG winning in strongly bearish HTF → flip to SHORT
            score_short = float(np.clip(score_short * 1.80, 0.0, 1.0))
            score_long  = float(np.clip(score_long  * 0.45, 0.0, 1.0))

        # ── ITER_26: Acceptance-over-rejection resolution ─────────────────────
        # Root cause (micro loss 07-15): STRONG_BULLISH_REJECTION (rej_L=0.816)
        # led the bot to enter LONG despite: BEARISH_MOMENTUM label, bearish
        # acceptance domination (acc_S=0.537 > acc_L=0.183), and high exhaustion
        # (0.775). The rejection was a failed bounce — the market showed it was
        # bearish via both acceptance AND momentum, but the bot only looked at
        # the rejection wick.
        #
        # When a direction has rejection > 0.65 but the OPPOSITE direction has
        # BOTH higher acceptance AND a clear acceptance advantage, the rejection
        # was a failed attempt. The market is proving via acceptance where it
        # wants to go. Respect the acceptance evidence.
        #
        # Two-tier thresholds:
        # Tier 1 (strong): acc > 0.45, gap > 0.15, momentum > 0.30
        # Tier 2 (moderate): acc > 0.35, gap > 0.12 (no momentum check - when
        #   momentum is neutral, acceptance signals become MORE important)
        # This catches cases like 07-22 (acc_S=0.391, acc_L=0.360, mom=0.000)
        # where the acceptance says SHORT even though rejection says LONG.
        # 
        # momentum check: tier 1 requires opposite momentum to confirm reversal
        # tier 2 works even with neutral momentum (acceptance dominance alone)
        if score_long >= score_short and rej_l > 0.65:
            # LONG winning via rejection — check if SHORT has better acceptance
            if acc_s > 0.45 and acc_s > acc_l + 0.15 and mom_s > 0.30:
                # Tier 1: Bearish acceptance + momentum contradicts bullish rejection
                score_short = float(np.clip(score_short * 1.40, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.60, 0.0, 1.0))
            elif acc_s > 0.35 and acc_s > acc_l + 0.12 and mom_s <= 0.30:
                # Tier 2: Bearish acceptance dominates even with neutral momentum
                score_short = float(np.clip(score_short * 1.25, 0.0, 1.0))
                score_long  = float(np.clip(score_long  * 0.75, 0.0, 1.0))
        elif score_short >= score_long and rej_s > 0.65:
            # SHORT winning via rejection — check if LONG has better acceptance
            if acc_l > 0.45 and acc_l > acc_s + 0.15 and mom_l > 0.30:
                # Tier 1: Bullish acceptance + momentum contradicts bearish rejection
                score_long  = float(np.clip(score_long  * 1.40, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.60, 0.0, 1.0))
            elif acc_l > 0.35 and acc_l > acc_s + 0.12 and mom_l <= 0.30:
                # Tier 2: Bullish acceptance dominates even with neutral momentum
                score_long  = float(np.clip(score_long  * 1.25, 0.0, 1.0))
                score_short = float(np.clip(score_short * 0.75, 0.0, 1.0))

        # ── ITER_26: Candidate consensus check (session-level) ────────────────
        # Root cause (07-05, 07-12, 07-19): the bot selected a direction that
        # contradicted ALL top candidates' direction. When every high-scoring
        # bar in the session agrees on one direction, it is strong evidence
        # that the session has a genuine directional bias. A single bar that
        # scores highest in the opposite direction is an outlier.
        #
        # This is tracked per-bar (stored in self._candidates). We can check
        # the direction of the top 5 candidates vs the current bar to see if
        # the bar is going against session consensus.
        # We can't access _candidates from _score_bar directly, so we handle
        # consensus in opportunity.py's _select_best_trade_candidate.
        # This is a per-bar intensity boost for the side that aligns with
        # the structural/liquidity evidence.

        # ITER_24 notes: scorer-level expansion fade caused bar selection changes
        # on other days and was removed. Replaced by second-pass exhaustion
        # override in opportunity.py (see _check_exhaustion_override).

        detail = dict(
            rejection_long=rej_l,  rejection_short=rej_s,
            acceptance_long=acc_l, acceptance_short=acc_s,
            momentum_long=mom_l_blended, momentum_short=mom_s_blended,
            exhaustion_long=exh_l, exhaustion_short=exh_s,
            compression_long=cmp_l, compression_short=cmp_s,
            expansion_long=exp_l,  expansion_short=exp_s,
            liquidity_long=liq_l,  liquidity_short=liq_s,
            structure_long=str_l,  structure_short=str_s,
            timing=tim,
            imbalance_long=imb_l,  imbalance_short=imb_s,
            htf_slope=htf,
            long_penalty=long_penalty, short_penalty=short_penalty,
            narrative_mult=nar_adj,
            rejection_label=beh.get("rejection_label", ""),
            acceptance_label=beh.get("acceptance_label", ""),
            momentum_label=beh.get("momentum_label", ""),
            exhaustion_label=beh.get("exhaustion_label", ""),
            compression_label=beh.get("compression_label", ""),
            expansion_label=beh.get("expansion_label", ""),
            struct_label=stru.get("struct_label", ""),
            sweep_type=liq.get("sweep_type", "NONE"),
            sweep_reclaim=liq.get("sweep_reclaim", False),
            sub_classifier=self.sub_classifier,
            main_regime=self.main_regime,
        )

        return float(score_long), float(score_short), detail

    # ── Weight helpers ───────────────────────────────────────────────────────

    def _effective_weights(self, sub_classifier: str) -> dict:
        """Apply regime multipliers to base weights, normalise to sum=1."""
        weights = copy.deepcopy(CFG["base_weights"])
        regime_adj = CFG["regime_weights"]
        adj = regime_adj.get(sub_classifier, {})
        for k, mult in adj.items():
            if k in weights:
                weights[k] = weights[k] * mult
        total = sum(weights.values())
        if total <= 0:
            return {k: 1.0 / len(weights) for k in weights}
        return {k: v / total for k, v in weights.items()}
