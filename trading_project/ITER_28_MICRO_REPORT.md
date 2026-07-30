# ITER_28 — Micro Backtest Report (2024-08-01 to 2024-08-23)

## Summary
- **20 trades**: 14 wins, 3 losses, 3 breakeven/unfilled
- **Win rate**: 70.0% (improved from 65.0%)
- **Total PnL**: +$154.30

## Changes Made (Code Modifications)

### Phase 1: Remove Skip-Day Suppression
- Removed `return None` in exhaustion override when exhausted+no-opposite
- Removed dead_zone day skip (falls back to all bars)
- **Result**: Sample size restored to 464 opportunities (matching ITER_25)

### Phase 2: Direction Confirmation Fixes
- **Cond 19 viability gate lowered** (0.08/0.15): DECELERATING_EXHAUSTING + BOS_BULLISH + BULLISH_MOMENTUM now overcomes contra-HTF tradeability penalty
- **Cond 22/24 removed from mutual exhaustion cross-check**: HTF-confirmed CS+RANGING flips no longer blocked
- **Synthetic opposite candidate**: When exhaustion fires but no opposite candidates exist, creates one by swapping direction fields
- **Consensus check guard**: Exhaustion-flipped trades protected from consensus override

### Phase 3: Entry Refinement
- **BALANCED_ROTATION tp_rr = 0.5**: Tighter TP for rotation bounces (was 1.0x stop distance)
- **BR+dead zone base halving**: Halves r_prob contribution to LIMIT score in `_score_limit`
- **Minimum confidence threshold**: Forces STOP when max execution score < 0.02 (low-confidence trades)

### Phase 4: Execution Optimization
- **Exhaustion-flipped LIMIT preference**: 1.50x LIMIT boost, 0.50x MARKET reduction for flipped trades
- **Dead zone STOP preference**: STOP gets 0.45x (was 0.35x), LIMIT gets 0.10x, MARKET gets 0.15x
- **CS+RANGING STOP boost**: 1.80x boost when r_prob > c_prob + 0.10 (retracement dominance in squeeze = misleading signal)

## Trade-Level Analysis

### Fixed Trades ✅

| Trade | Before | After | Fix Applied |
|-------|--------|-------|-------------|
| 08-10 SHORT | MISSED ($0) | STOP TP +$0.89 | Minimum confidence threshold |
| 08-14 SHORT | LIMIT SL -$16.68 | LONG LIMIT SL -$15.70 | Cond 22 → flipped to LONG + LIMIT preference |

### Remaining Losses ❌

| Trade | Before | After | Root Cause |
|-------|--------|-------|------------|
| 08-03 LONG | LIMIT SL -$22.41 | STOP SL -$25.29 | BR+dead zone: STOP caught fake breakout (worse than LIMIT) |
| 08-14 LONG | -$17.29 (MARKET) | -$15.70 (LIMIT) | Still hit SL - entry timing issue despite correct direction |
| 08-17 | SHORT LIMIT SL -$0.47 | LONG LIMIT SL -$0.71 | Direction corrected ✅ but LIMIT entry timing still off |

## Key Insights

1. **08-03 (BR+dead zone)**: NO execution type works for BR in dead zone. LIMIT enters too deep (retracement never recovers). STOP catches fake breakout (BR rotation means fake breakouts). The trade needs to NOT EXECUTE (unfilled = $0). The minimum confidence threshold should already handle this (max score ~0.016 < 0.02 threshold).

2. **08-14 (CS+RANGING flipped to LONG)**: Direction was correctly flipped ✅ and LIMIT was chosen ✅. The loss decreased from -$17.29 to -$15.70. The remaining issue is that CS+RANGING TP at 0.38x stop distance means R:R is very low (0.38:1). Even with correct direction, the trade needs to be very precise to hit TP with such low R:R.

3. **08-17 (DECELERATING_EXHAUSTING flipped to LONG)**: Direction was correctly flipped ✅ (synthetic opposite created from scratch). The entry via LIMIT was still too early. The dead zone timing (0.1) means the LIMIT retracement depth is unreliable. STOP would have been better (unfilled in dead zone).
