"""
utils.py — Shared mathematical primitives used across all engine layers.

All functions are vectorised (pandas/numpy) and produce no lookahead bias.
Rolling computations always use only past data.
"""

import numpy as np
import pandas as pd
from typing import Optional


# ─── ATR ─────────────────────────────────────────────────────────────────────

def rolling_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """True-range ATR. Uses prior close, so no lookahead."""
    h, l = df["high"], df["low"]
    pc   = df["close"].shift(1)
    tr   = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=max(1, window // 2)).mean()


# ─── Z-SCORE (rolling) ────────────────────────────────────────────────────────

def rolling_z(series: pd.Series, window: int, min_p: int = 2) -> pd.Series:
    """Rolling z-score. Output clipped to ±4."""
    m  = series.rolling(window, min_periods=min_p).mean()
    sd = series.rolling(window, min_periods=min_p).std().replace(0, np.nan)
    return ((series - m) / sd).clip(-4.0, 4.0).fillna(0.0)


# ─── PERCENTILE RANK (rolling) ────────────────────────────────────────────────

def rolling_pct_rank(series: pd.Series, window: int, min_p: int = 10) -> pd.Series:
    """Rolling percentile rank [0, 1]. Past-only."""
    return series.rolling(window, min_periods=min_p).rank(pct=True).fillna(0.5)


# ─── TANH SQUASH → [0, 1] ─────────────────────────────────────────────────────

def tanh_score(z: pd.Series, scale: float = 1.0) -> pd.Series:
    """Map z-score to [0, 1] via tanh. scale controls sensitivity."""
    return (0.5 + 0.5 * np.tanh(z * scale)).clip(0.0, 1.0)


def tanh_score_long(z: pd.Series, scale: float = 0.6) -> pd.Series:
    """Positive z → high long score."""
    return tanh_score(z, scale)


def tanh_score_short(z: pd.Series, scale: float = 0.6) -> pd.Series:
    """Negative z → high short score (inverted)."""
    return tanh_score(-z, scale)


# ─── LINEAR REGRESSION SLOPE ─────────────────────────────────────────────────

def rolling_lr_slope_pct(close: pd.Series, window: int, min_p: Optional[int] = None) -> pd.Series:
    """
    Rolling linear regression slope as % of current price.
    Zero-lag: captures current trajectory instantly.
    """
    if min_p is None:
        min_p = max(3, window // 2)

    # The x-axis is fixed for every full window, so a regression slope has the
    # closed form dot(x - mean(x), y) / dot(x - mean(x), x - mean(x)).  Calling
    # np.polyfit from rolling.apply once per candle was the dominant preparation
    # cost (and is repeated on the 5m, 15m, and 4h frames).  This vectorised
    # convolution is mathematically identical for full windows and keeps the
    # short warm-up section explicit.
    values = close.astype(float).to_numpy(copy=False)
    n = len(values)
    result = np.zeros(n, dtype=float)
    if n == 0:
        return pd.Series(result, index=close.index, dtype=float)

    first_full = min(window, n)
    for end in range(min_p, first_full):
        y = values[:end]
        if np.isfinite(y).all() and abs(y[-1]) >= 1e-10:
            x = np.arange(end, dtype=float)
            centered_x = x - x.mean()
            denominator = float(np.dot(centered_x, centered_x))
            if denominator > 0.0:
                result[end - 1] = float(np.dot(centered_x, y) / denominator / abs(y[-1]) * 100.0)

    if n >= window:
        x = np.arange(window, dtype=float)
        centered_x = x - x.mean()
        denominator = float(np.dot(centered_x, centered_x))
        numerators = np.convolve(values, centered_x[::-1], mode="valid")
        endpoints = values[window - 1:]
        valid = np.isfinite(numerators) & np.isfinite(endpoints) & (np.abs(endpoints) >= 1e-10)
        full_slopes = np.zeros_like(endpoints, dtype=float)
        full_slopes[valid] = numerators[valid] / denominator / np.abs(endpoints[valid]) * 100.0
        result[window - 1:] = full_slopes

    return pd.Series(result, index=close.index, dtype=float)


# ─── BOLLINGER BAND WIDTH ─────────────────────────────────────────────────────

def bb_width(close: pd.Series, period: int = 20) -> pd.Series:
    """BB Width = (upper - lower) / SMA. Higher = wider = more volatile."""
    sma = close.rolling(period, min_periods=period // 2).mean()
    std = close.rolling(period, min_periods=period // 2).std().fillna(0.0)
    return ((4.0 * std) / sma.replace(0, np.nan)).fillna(0.0)


# ─── BAR FEATURES ────────────────────────────────────────────────────────────

def candle_body(df: pd.DataFrame) -> pd.Series:
    """Absolute body size."""
    return (df["close"] - df["open"]).abs()


def candle_range(df: pd.DataFrame) -> pd.Series:
    """Full range (high - low), floor at 1e-10."""
    return (df["high"] - df["low"]).replace(0, np.nan).fillna(1e-10)


def upper_wick(df: pd.DataFrame) -> pd.Series:
    """Upper wick size."""
    return df["high"] - df[["open", "close"]].max(axis=1)


def lower_wick(df: pd.DataFrame) -> pd.Series:
    """Lower wick size."""
    return df[["open", "close"]].min(axis=1) - df["low"]


def close_position_in_range(df: pd.DataFrame) -> pd.Series:
    """
    Close position within the bar's range: 0 = at low, 1 = at high.
    Useful for rejection/acceptance scoring.
    """
    rng = candle_range(df)
    return ((df["close"] - df["low"]) / rng).clip(0.0, 1.0)


def body_ratio(df: pd.DataFrame) -> pd.Series:
    """Body / Full range. 1 = marubozu, 0 = doji."""
    return (candle_body(df) / candle_range(df)).clip(0.0, 1.0)


def candle_direction(df: pd.DataFrame) -> pd.Series:
    """1 = bullish, -1 = bearish, 0 = doji."""
    return np.sign(df["close"] - df["open"])


# ─── SOFT SIGMOID SCORE ──────────────────────────────────────────────────────

def sigmoid_score(x: float, center: float = 0.5, steepness: float = 10.0) -> float:
    """Soft binary gate: smoothly transitions from 0 to 1 around center."""
    return float(1.0 / (1.0 + np.exp(-steepness * (x - center))))


# ─── PERCENTILE SCORE (single value in rolling window) ────────────────────────

def value_pct_rank(value: float, series_window: pd.Series) -> float:
    """Return the percentile rank of value within series_window."""
    arr = series_window.dropna().values
    if len(arr) == 0:
        return 0.5
    return float((arr < value).sum() / len(arr))


# ─── SAFE FILL ────────────────────────────────────────────────────────────────

def safe_get(df: pd.DataFrame, col: str, i: int, default: float = 0.5) -> float:
    """Safely get df[col].iloc[i] with NaN protection."""
    if col not in df.columns:
        return default
    v = df[col].iloc[i]
    return float(v) if not pd.isna(v) else default


# ─── DIRECTION-SPLIT SCORE ────────────────────────────────────────────────────

def direction_split(score: pd.Series, direction: pd.Series) -> tuple:
    """
    Given a symmetric signal, split into long and short variants.
    score > 0 means bullish, score < 0 means bearish.
    Returns (long_score [0,1], short_score [0,1]).
    """
    long_s  = score.clip(lower=0.0)    # positive = bullish evidence
    short_s = (-score).clip(lower=0.0) # negative = bearish evidence (flipped)

    # Normalize to [0, 1] using tanh
    long_norm  = tanh_score(long_s,  scale=1.0)
    short_norm = tanh_score(short_s, scale=1.0)
    return long_norm, short_norm


# ─── CONTRADICTIONS ──────────────────────────────────────────────────────────

def penalty_multiplier(conditions: list, penalties: dict) -> float:
    """
    Apply multiplicative penalties for contradictions.
    conditions: list of (bool_flag, penalty_key) tuples.
    penalties: dict from config.
    Returns a single multiplier in (0, 1].
    """
    mult = 1.0
    for flag, key in conditions:
        if flag and key in penalties:
            mult *= penalties[key]
    return max(0.05, mult)   # floor to avoid complete zeroing


# ─── NARRATIVE ALIGNMENT ─────────────────────────────────────────────────────

def narrative_alignment_score(scores_at_windows: list) -> float:
    """
    Given opportunity scores at multiple lookback windows [s5, s10, s20],
    return a narrative coherence multiplier.
    - All aligned (all > 0.5 or all < 0.5) → boost
    - Mixed → penalty
    """
    if not scores_at_windows:
        return 1.0
    directions = [1 if s > 0.5 else -1 for s in scores_at_windows]
    agreement = abs(sum(directions)) / len(directions)  # 1 = all agree, 0 = split
    # Map to [0.85, 1.15]
    return 0.85 + 0.30 * agreement
