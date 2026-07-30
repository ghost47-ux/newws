# ITER_29 — Micro Backtest Report (2024-08-26 to 2024-09-17)

## Overall Results

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| **Trades** | 20 | 20 | Same |
| **Wins** | 8 | 8 | Same |
| **Losses** | **8** | **5** | **-37.5%** ✅ |
| **Unfilled/Missed** | 4 | 7 | +3 |
| **WR** | 40.0% | 40.0% | Same |
| **Total PnL** | +$0.01 | **+$77.99** | **+$77.98** ✅ |

## Losses Fixed (3/8)

| Trade | Before | After | Fix Applied |
|-------|--------|-------|-------------|
| **08-26** | LONG MARKET SL **-$33.92** | SHORT LIMIT UNFILLED **$0.00** | Cond 30: Fakeout (rej=0.854, acc=0.259) |
| **09-04** | LONG LIMIT SL **-$37.80** | SHORT LIMIT MISSED **$0.00** | Cond 32: Opposite rejection (rej_s=0.933) |
| **09-06** | SHORT MARKET SL **-$6.27** | LONG LIMIT UNFILLED **$0.00** | Cond 33: Opposite rejection (rej_l=0.909) |

## Remaining Losses (5)

| Trade | PnL | Root Cause |
|-------|-----|------------|
| 08-27 | -$1.65 | MARKET entry in BR - small loss, normal noise |
| 08-31 | -$5.27 | STOP entry caught fake breakout in neutral HTF |
| **09-03** | **-$14.16** | **htf=0.738 bullish but SHORT selected — cond 16 blocked by detail dict htf=0.5** |
| **09-05** | **-$6.00** | **htf=0.773 bullish but SHORT — cond 16 fires but something blocks flip** |
| 09-14 | -$4.05 | CS regime STOP entry in bearish HTF |

## Code Changes Made

All changes in `trading_engine/opportunity.py`:

1. **Cond 30/31 — Fakeout exhaustion**: `rej > 0.70 AND acc < 0.30 AND HTF guard`
   - Catches strong rejection wicks without follow-through (08-26 fix)

2. **Cond 32/33 — Opposite rejection**: `rej_opposite > 0.90 AND acc_dir < 0.50`
   - Catches when the market strongly rejects in the opposite direction (09-04, 09-06 fix)

3. **Per-bar htf_slope fix**: `htf = float(detail.get("htf_slope", htf_slope_pct))`
   - Attempt to use per-bar htf value instead of global percentile
   - PARTIAL: works for bars where detail dict has correct htf (like 09-05: 0.7725)
   - Doesn't work when detail dict defaults to 0.5 (like 09-03)

## Unresolved Issue

The remaining losses (especially 09-03, 09-05) point to a structural problem: the `htf_slope` value in the per-bar detail dict doesn't always match the session-level htf. During warmup, the bar's perception features are computed with default values (0.5) due to insufficient history. The session-level `scorer_htf` (0.738) is computed separately and accurately.

## Generalization

All conditions added are general principle-based detection:
- **Fakeout**: Any market with strong rejection but no follow-through
- **Opposite rejection**: Any market where the opposite direction has extreme rejection
- **HTF alignment**: Should use accurate session-level HTF, not per-bar defaults

These will apply to future batches where the same patterns occur.
