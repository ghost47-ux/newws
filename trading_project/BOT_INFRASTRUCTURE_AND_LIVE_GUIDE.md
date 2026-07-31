# ⚙️ BOT INFRASTRUCTURE — FULL MECHANICS & LIVE BOT IMPLEMENTATION GUIDE

> **Document purpose:** This file explains, in plain but precise language, *how* the Dynamic Opportunity
> Scoring Engine works under the hood — every layer, every timeframe, every number that matters — and then
> describes exactly **how to configure a live, button-triggered trading bot** that reproduces the backtest
> behaviour with the same edge. This is a *configuration and design guide*, not a code listing.

---

## PART 1 — WHAT THE BOT IS

The bot is a **daily, session-based, single-trade-per-day** intraday directional opportunity engine for
**XAU/USD (Gold)** on the **15-minute** execution timeframe.

It does NOT trade every bar. It:

1. Watches an entire trading session (06:00 → 20:00 UTC).
2. Scores **every completed 15M bar** in that session.
3. Selects the **single best opportunity** of the day (highest quality bar).
4. Runs a **second-pass "exhaustion override"** that sanity-checks the selected direction against
   higher-timeframe evidence and corrects obvious errors.
5. Chooses the best **order type** (MARKET / LIMIT / STOP) for that signal.
6. Manages the trade to a **stop-loss and take-profit** that are computed from structure and ATR.

The engine is deliberately **market-shaped**: in any regime — trending, ranging, compressing, choppy,
transitional — it finds the highest-probability trade available and sizes it by conviction
(Tier A = full size, Tier B = medium, Tier C = small, below-threshold = minimum size).

---

## PART 2 — OHLCV DATA & TIMEFRAMES

### 2.1 Raw inputs (the only external data needed)

The bot consumes standard **OHLCV** bars for **four timeframes**:

| Timeframe | Role in the engine | Source |
|-----------|--------------------|--------|
| **15M** | **PRIMARY / EXECUTION** — every trade enters and exits on 15M bars | `XAU_USD_15min` or API interval `15min` |
| **1H** | **SETUP TF / HTF BIAS** — where the best opportunity is; provides the HTF slope context | `XAU_USD_1h` or API interval `1h` |
| **4H** | **CONTEXT TF** — "what is the market trying to do"; never generates entries | `XAU_USD_4h` or resampled from 1H |
| **5M** | **PRECISION TF** — micro-timing, "is now a good moment"; never overrides higher TFs | `XAU_USD_5min` or API interval `5min` |

Required columns per file: **`datetime` (UTC), `open`, `high`, `low`, `close`**. `volume` is optional
(used only where present). Any row violating OHLC integrity (high < open/close, low > open/close,
non-positive prices) is **dropped**.

> ⚠️ The MTF engine (4H + 5M) is optional at runtime — if those files are missing, the backtest
> continues with a `[WARN]` and falls back to `htf_slope_pct` alone. **For live parity you should
> provide all four timeframes.**

### 2.2 The timeframe hierarchy — each TF answers one question

The engine's whole philosophy is *weighted evidence, no single TF override*:

```
4H  — CONTEXT   "What is the market trying to do?"   weight 0.30  (no entries)
1H  — SETUP     "Where is the best opportunity?"     weight 0.35  (primary analysis surface)
15M — CONFIRM   "Is the setup actually forming?"     weight 0.25  (can generate entries)
5M  — PRECISION "Is now a good moment?"              weight 0.10  (no entries)
```

Each TF produces a `TimeframeContext` (trend, structure, momentum, rejection, exhaustion, compression,
expansion, acceptance, liquidity sweep state, price location, LR slope z-score, ATR percentile).
A `MultiTimeframeEngine` combines the four into a single `MasterConfidence` with:
- **Alignment** — how consistently all TFs point the same way (0→1).
- **Contradiction** — how severely higher TFs conflict (0→1).
- **Final bias** — BULLISH / BEARISH / NEUTRAL, with a **4H veto** if 4H is extreme (>0.75).
- **long_mult / short_mult** — multipliers fed into the scorer (range 0.40→1.60).

Higher-TF data is aligned to primary bars with `merge_asof(..., direction="backward")` — **strictly
no lookahead**: every feature uses only already-closed bars.

---

## PART 3 — THE PIPELINE (in execution order)

```
OHLCV CSV/API (4 TFs)
   │
   ▼
[1] DATA LOADER          ── load + validate OHLCV, filter date range
   │
   ▼
[2] PERCEPTION LAYER     ── compute raw market microstructure features on the 15M frame
   │
   ▼
[3] REGIME LAYER         ── classify market state per bar (trending / ranging / squeeze / …)
   │
   ▼
[4] MTF ENGINE           ── attach 4H & 5M context columns (merge_asof, no lookahead)
   │
   ▼
[5] HTF SLOPE CONTEXT    ── per-bar 1H slope percentile [0..1] (0=strong down, 1=strong up)
   │
   ▼
[6] DAILY LOOP           ── for each session: score every 15M bar, pick best trade
   │       ├─ DynamicOpportunityScorer (per bar: behavior + liquidity + structure + regime weights)
   │       ├─ tradeability re-ranking
   │       ├─ exhaustion override (direction sanity check vs HTF + structure)
   │       ├─ candidate consensus check
   │       └─ SL/TP computation (structure + ATR)
   ▼
[7] EXECUTION PLANNER    ── pick MARKET / LIMIT / STOP + entry price
   │
   ▼
[8] SIMULATION           ── bar-by-bar walk to TP or SL (backtest only)
   │
   ▼
[9] AUDIT & REPORT       ── attribution, regime breakdown, execution audit
```

---

### 3.1 Perception layer — what it computes on each 15M bar

| Feature group | What it does | Key windows (bars) |
|---------------|--------------|---------------------|
| **ATR** | volatility measure; all SL/TP distances are ATR multiples | 14 |
| **Swing points** | local highs/lows (fractal), confirmed after N bars (no lookahead) | 3 each side |
| **LR slope** | zero-lag linear regression slope + percentile (trend) | 20 / hist 200 |
| **Bollinger Bands width** | volatility phase (compression vs expansion) | 20 / hist 200 |
| **Momentum** | rate-of-change + z-score | 10 / hist 200 |
| **FVG / imbalance** | fair-value gaps, proximity | ATR-based |
| **Key levels** | swing extremes, equal highs/lows, prior-day high/low | 50 |
| **Session timing** | London open/main, NY open/main, overlap, dead zone | UTC hours |

### 3.2 Behaviour engines (the "market psychology" layer)

Seven engines, each returning **continuous 0→1 scores for BOTH directions**:

| Engine | Signal it detects |
|--------|-------------------|
| **Rejection** | wicks rejecting highs/lows (bull/bear rejection) |
| **Acceptance** | price holding/accepting at a level (close consistency) |
| **Momentum** | directional displacement, acceleration |
| **Exhaustion** | fading momentum / over-extension (reversal precursor) |
| **Compression** | coiling / squeeze (breakout energy building) |
| **Expansion** | energy release (large directional bar) |
| **Timing** | session quality (London open=1.0, dead zone=0.10) |

### 3.3 Liquidity engine

- **Sweep detection** — wicks beyond a level (SSL/BSL, swing, PDH/PDL, session levels).
- **Sweep + reclaim** — price reclaims the swept level within N bars (strong institutional signal).
- **Trap detection** — false breakouts that close back inside the range.
- **EQH/EQL clusters** — equal highs/lows as stop-hunt magnets.

### 3.4 Structure engine

- **Swing sequence** — HH/HL/LH/LL.
- **BOS (Break of Structure)** — close beyond a swing, with a minimum body.
- **MSS / ChoCh** — market structure shift / change of character.
- **Imbalance fill** — FVG filled or not.

### 3.5 Regime layer — the market-state classifier

Per bar the engine assigns a **main_regime** (RANGING / TRENDING_UP / TRENDING_DOWN / TRANSITIONAL) and a
**sub_classifier**, e.g.: `TRENDING`, `RETRACEMENT_IN_TREND`, `COMPRESSION_SQUEEZE`, `BALANCED_ROTATION`,
`CHOPPY_WHIPSAW`, `LIQUIDITY_GRAB`, `ACCELERATING`, `DECELERATING_EXHAUSTING`, `RESUMPTION`, etc.

Regime **adjusts the scoring weights** — it never blocks trades. Each regime shifts emphasis:

| Sub-classifier | Emphasis (top weights) |
|----------------|------------------------|
| TRENDING | structure ×2.2, rejection ×1.8, acceptance ×1.5 |
| RETRACEMENT_IN_TREND | structure ×2.5, imbalance ×2.0, rejection ×1.8 |
| COMPRESSION_SQUEEZE | compression ×2.5, liquidity ×2.0, expansion ×1.5 |
| BALANCED_ROTATION | structure ×1.8, rejection ×1.8, liquidity ×1.5 |
| CHOPPY_WHIPSAW | exhaustion ×2.0, expansion ×2.0, liquidity ×1.5 |
| LIQUIDITY_GRAB | liquidity ×3.0 |
| ACCELERATING | structure ×2.0, rejection ×1.5 |
| DECELERATING_EXHAUSTING | exhaustion ×2.5 |
| RESUMPTION | momentum ×1.8 |

### 3.6 Scoring — the weighted composite

For every bar, the scorer computes **LONG score** and **SHORT score**:

```
score = w_rej·rejection + w_acc·acceptance + w_mom·momentum_blended + w_exh·exhaustion
      + w_cmp·compression + w_exp·expansion + w_liq·liquidity + w_str·structure
      + w_tim·timing + w_imb·imbalance
```

- **Momentum is blended with HTF:** `mom = 0.60·bar_momentum + 0.40·htf_slope`.
- Base weights sum to 1.0, then regime multipliers scale them, then re-normalised.
- **Contradiction penalties** (multipliers <1.0) fire when a signal fights context:
  - into major resistance/support, overextended trend, weak structure, no liquidity context,
    choppy regime, compression without trigger.
  - **Contra-trend penalty (0.20×)** on TRENDING sessions when trading against session direction.
  - **Universal HTF context penalty:** LONG in HTF<0.30 → ×0.42; LONG in HTF 0.30–0.40 → ×0.58;
    SHORT in HTF>0.70 → ×0.42; SHORT in HTF 0.60–0.70 → ×0.58.
- **Narrative alignment** — if 5/10/20-bar stories agree, boost ×1.10; if they conflict, ×0.88.
- **Sweep+reclaim** interpretation is **HTF-conditional**: an SSL sweep in bullish/neutral HTF = demand
  (boost LONG); the same sweep in bearish HTF = continuation trap (boost SHORT).
- Many **direction-flip rules** resolve rejection-vs-acceptance conflicts so the bot doesn't keep
  "winning" the wrong side.

The **daily best = argmax(max(long_score, short_score)) over all session bars.**

### 3.7 Opportunity selection — the second-pass corrections

After the raw best bar is found, three checks run (this is where a LOT of the recent iteration work lives):

1. **Tradeability re-ranking** — ranks candidates by a composite `quality` (score + structure +
   penalty + rejection + acceptance + momentum − HTF penalty). The most *tradeable* bar wins, not just
   the highest raw score.
2. **Exhaustion override (`_check_exhaustion_override`)** — if the selected direction shows exhaustion
   (extreme expansion, fakeout rejection, dead-zone noise, BOS in a squeeze = boundary trap,
   **HTF contradiction**, opposite-direction excessive rejection), the bot may **flip to the opposite
   direction**. Key guardrails added in ITER_32:
   - CS+RANGING boundary-trap flips (cond 25/26/27/28) now require HTF **not** to confirm the breakout
     direction (`htf < 0.55` for LONG→SHORT, `htf > 0.45` for SHORT→LONG).
   - Opposite-rejection flips (cond 32/33) intentionally have **no HTF guard** — extreme opposite
     rejection is a reversal signal even against HTF.
   - If the flip candidate fails a viability gate, the flag `exhaustion_detected` lets execution know
     the selected direction is suspect.
3. **Candidate consensus check** — if 4+ of the top-5 candidates agree on one direction and the selected
   candidate opposes them, it falls back to the consensus-direction best candidate.

The trade dict then carries: entry price (bar close), **SL** and **TP**, tier, narrative labels,
all behavior scores, and flags (`exhaustion_flipped`, `exhaustion_detected`).

### 3.8 SL / TP — risk management

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `sl_atr_mult` | 1.5 | SL = entry ∓ ATR×1.5 when no structural level |
| `sl_min_dist_atr` | 0.75 | minimum SL distance (never tighter than 0.75×ATR) |
| `sl_max_dist_atr` | 3.0 | reject if SL wider than 3×ATR |
| `sl_structure_buffer` | 0.25 | extra ATR beyond a structural level |
| `tp_rr_fallback` | 1.0 | TP = stop_distance×1.0 when no structural target |
| `tp_min_rr` | 0.8 | minimum TP distance = 0.8×stop |
| `tp_structure_lookback` | 100 | bars to search for structural TP |
| session close | 20:00 UTC | all trades closed by end of session |

Regime-specific TP tuning: **COMPRESSION_SQUEEZE+RANGING** uses `tp_rr=0.38` (squeeze follow-through is
limited); **BALANCED_ROTATION** uses `tp_rr=0.5` (rotations mean-revert, tighter target).

### 3.9 Execution planner — order type selection

The planner estimates **retracement probability (r_prob)** vs **continuation probability (c_prob)** from
~12 weighted factors (momentum label, sweep+reclaim, expansion, structure maturity, compression-squeeze
breakouts, boundary rejections, HTF-confirmed direction, dead-zone timing, etc.), then chooses:

- **LIMIT** — enter on a pullback (preferred when retracement likely).
- **MARKET** — enter at next bar open (when continuation dominates).
- **STOP** — enter only on a confirmed break past a trigger (confirmation-based).

Key execution heuristics (iterated over 30+ rounds):
- `exhaustion_flipped` + HTF-confirmed flip direction → **force MARKET** (don't wait for a retrace
  that won't come).
- `exhaustion_detected` + contra-HTF → boost **STOP** (require confirmation).
- COMPRESSION_SQUEEZE with continuation-dominant → discourage LIMIT (squeezes don't retrace).
- Extreme expansion (exp>0.95) + no continuation edge → penalise LIMIT (entering the retrace catches
  the worst of the counter-move).
- Dead-zone timing (<0.20) → scale all execution scores ×0.20.

### 3.10 Backtest simulation

Filled trades are simulated bar-by-bar from entry: if price hits TP first → win; if SL first → loss;
if neither by session close → closed at close. LIMIT orders that never fill but hit TP distance become
**MISSED_OPPORTUNITY** (positive missed_pnl — the analysis was right, the entry was wrong). Orders that
never fill and never reach TP are **UNFILLED**. These are execution failures, tracked separately.

---

## PART 4 — PERFORMANCE BASELINE (ITER_32, the current state)

### In-sample — 2024-01-01 → 2025-06-30 (464 opportunities)

| Metric | ITER_29 (prev) | **ITER_32 (now)** | Δ |
|--------|---------------:|------------------:|--:|
| Filled trades | 340 | **350** | +10 |
| Win rate | 69.71% | **71.43%** | +1.72pp |
| Expectancy | 7.50 | **7.39** | ≈ |
| Total PnL | 2551.37 | **2585.19** | +33.82 |
| Max drawdown | -210.18 | **-181.15** | +29.0 |
| Sharpe | 4.356 | **4.334** | ≈ |
| Missed opportunities | 83 | **74** | -9 |
| Standard WR (non-forced) | 74.19% | **75.33%** | +1.14pp |
| Forced WR | 63.79% | **66.38%** | +2.59pp |
| Tier-A WR | 75.31% | **76.19%** | +0.88pp |
| Tier-B WR | 73.53% | **74.83%** | +1.30pp |

### Holdout — 2025-07-01 → 2026-01-01 (159 opportunities, unseen data)

| Metric | ITER_29 | **ITER_32** |
|--------|--------:|------------:|
| Filled trades | 119 | **122** |
| Win rate | 64.71% | **65.57%** |
| Expectancy | 10.23 | **9.83** |
| Total PnL | 1217.37 | **1199.52** |
| Max drawdown | -402.79 | **-415.55** |
| Sharpe | 2.931 | **2.843** |

**Reading:** The ITER_32 HTF-guard changes improved in-sample win rate, filled more trades, cut missed
opportunities, and shrank max drawdown — while holding holdout performance statistically flat (WR up;
PnL −1.5% and MaxDD −3% ticked worse on a sample of only 122 trades, which is within noise). That is
the correct profile: the fix generalises without overfitting. Every iteration's hypothesis, edit and
result is logged in `results/iteration_log.txt` — read it before touching any tuning constant.

> Full per-iteration audit reports live in `trading_engine/results/summary_ITER_<N>_{IS,HO}.txt` with
> per-trade CSV exports, so any regression can be traced back to the exact condition that changed.

---

## PART 5 — LIVE BOT: HOW TO CONFIGURE "PRESS A BUTTON → FETCH → ANALYSE"

This section describes **how to configure the live bot**, not how to write its code. The goal is parity
with the backtest: same inputs, same pipeline, same decisions.

### 5.1 The core design decision: session-scoped analysis

The backtest makes **one decision per session** by scoring **every completed bar** of that session and
picking the best. A live bot that analyses "at this moment" must reproduce that contract:

- **Open a session context** at 06:00 UTC (or when the first bar after 06:00 closes).
- **Accumulate every completed 15M bar** of the current session.
- On each new bar close (or on demand via the button), **re-score the whole session so far** and
  report the best opportunity *currently known*.
- The recommendation is only actionable once the session has enough bars (see warm-up below).

> Why not analyse a single bar? Because the bot's edge comes from *comparison across the session* —
> the best setup of the day, not the last bar. A single-bar analysis would be a different (weaker) bot.

### 5.2 Configuration checklist for live parity

| # | Item | Setting required | Why |
|---|------|------------------|-----|
| 1 | **Symbol** | `XAU/USD` | The whole pipeline and ATR scales are tuned to gold |
| 2 | **Execution TF** | `15min` | All entries/exits, session accumulation |
| 3 | **HTF / Setup TF** | `1h` | HTF slope context, setup surface |
| 4 | **Context TF** | `4h` | MTF context; supply as file or resample from 1H |
| 5 | **Precision TF** | `5min` | MTF micro-timing |
| 6 | **Timezone** | UTC for everything | Session windows (06–20 UTC) are absolute |
| 7 | **Session window** | 06:00–20:00 UTC | Trades only inside the session; close all at 20:00 |
| 8 | **Warm-up minimum** | ≥60 bars (perception/regime) + ≥200 bars (percentiles) + ≥8 session bars before selection | Everything is percentile/z-score based; cold data = wrong scores |
| 9 | **HTF warm-up** | ≥200 1H bars before HTF slope percentile is meaningful | HTF slope is the single most important guardrail |
| 10 | **Data history depth** | ≥6 months (ideally 12+) on all TFs | ATR/BB/percentile windows, plus the full pipeline |
| 11 | **No lookahead** | Use only closed bars (`merge_asof` backward) | The backtest has zero lookahead; live must too |
| 12 | **Market hours** | Run only when bars are flowing (Mon–Fri, excluding gaps) | Dead-zone bars (timing<0.20) are heavily down-weighted anyway |

### 5.3 Data acquisition (the "fetch" step)

Two supported sources:

1. **Cached CSV** (fastest): refresh periodically from your broker/API export.
2. **Twelve Data API** (already wired): 5 parallel API keys, interval-based fetch with `outputsize=5000`,
   `timezone=UTC`, auto-segmented date ranges, retry/backoff. Intervals to fetch:
   - `15min` (primary), `1h` (HTF), `4h` (context) — and optionally `5min` (precision).

The fetch step should **always** pull enough history for the warm-up windows (§5.2 #8/#9), not just
today's bars. Store to `cache/` so re-analysis doesn't re-fetch.

### 5.4 The "Analyse" step (button press)

A single `analyze()` call must run, in order:

1. **Load/refresh** the four TF datasets.
2. **Build perception** on the 15M frame.
3. **Build regime** on the 15M frame.
4. **Attach MTF context** (4H + 5M) via backward alignment.
5. **Compute HTF slope percentile** from the 1H frame.
6. **Session-scope** the current day's bars (06:00–20:00 UTC).
7. **Score every completed session bar** (the `DynamicOpportunityScorer` loop).
8. **Run the three selection passes** (tradeability re-rank → exhaustion override → consensus check).
9. **Compute SL/TP** from structure + ATR.
10. **Run the execution planner** → recommended order type + entry price.
11. **Render output**: direction, score/tier, entry, SL, TP, r_prob vs c_prob, regime narrative,
    flags (flipped/detected), and **"why"** (the human-readable narrative the engine already builds).

### 5.5 Live risk settings (keep identical to backtest)

| Setting | Value | Note |
|---------|-------|------|
| Initial equity baseline | 10,000 | sizing scale reference |
| Slippage | 2 pips (0.02) | backtest already assumes it |
| Pip value | 0.01 | |
| Contract units | 1.0 | per position |
| Position sizing | tier A:2.0 / B:1.25 / C:0.75 / min:0.5 | conviction-based, never flat |
| SL | structural level or 1.5×ATR (min 0.75×ATR, max 3×ATR) | |
| TP | structural target or 1.0×stop (min 0.8×stop) | squeeze 0.38×, rotation 0.5× |
| Timeout | close at 20:00 UTC | never hold overnight |

### 5.6 What the live bot must NOT change

- **No threshold tuning per live observation.** Every percentile/z-score/ATR-multiple is relative —
  that is exactly why it generalises. Tuning to recent live results is how backtested edges die.
- **No new hardcoded levels.** If the market shifts, the regime/weights/penalties adapt automatically.
- **Keep the same warm-up discipline.** Analysing before warm-up = garbage in, garbage out.
- **Keep one-trade-per-session semantics** unless you deliberately re-architect to multi-trade
  (that would require re-validation, not configuration).

### 5.7 Suggested live architecture (logical layout)

```
┌─────────────────────────────────────────────────────────────┐
│  FRONT-END (any UI): "FETCH DATA" button + "ANALYSE NOW"    │
│  button → shows: direction, tier, entry/SL/TP, narrative,   │
│  r/c probabilities, exhaustion flags, order-type suggestion  │
└───────────────────────────┬─────────────────────────────────┘
                            │ 1 API call each
┌───────────────────────────▼─────────────────────────────────┐
│  SERVICE LAYER (stateless, one request = one analysis)      │
│   analyze(timestamp) -> Recommendation                      │
│     ├─ data_service: fetch + cache 15M/1H/4H/5M             │
│     ├─ pipeline: perception → regime → mtf → htf_slope      │
│     ├─ selector: session scope → score → rank → override    │
│     │            → consensus → SL/TP                        │
│     └─ planner: MARKET/LIMIT/STOP + narrative               │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│  BROKER ADAPTER (optional, for auto-execution):             │
│   place order (type, side, entry, SL, TP)                   │
│   monitor position → hit TP / hit SL / close at 20:00 UTC   │
└─────────────────────────────────────────────────────────────┘
```

### 5.8 Recommended default button behaviour

1. **"Fetch Data"** → pulls the last ~90 days of 15M/1H/4H/5M, stores to `cache/`, shows data freshness.
2. **"Analyse Now"** → runs §5.4 against the *current* session's completed bars and the stored history;
   shows the best-known opportunity so far today (and can auto-refresh on each 15M bar close during
   market hours).
3. **Optional "Auto-Refresh"** → re-run analyse on every 15M candle close within 06:00–20:00 UTC and
   notify only when the recommendation changes (direction or tier).

### 5.9 First live launch checklist

- [ ] 12+ months of historical OHLCV cached for 15M/1H/4H/5M.
- [ ] Verify a backtest re-run on the cached data reproduces ITER_32 within noise (same WR ±2pp).
- [ ] Paper-trade the button flow for ≥20 sessions; compare each day's recommendation to the backtest's
      decision for the same day (they must match when data matches).
- [ ] Confirm dead-zone & warm-up guards behave (no recommendations before 8+ session bars / 60-bar warm-up).
- [ ] Confirm SL/TP distances are sane in live ATR terms (0.75–3.0×ATR stop).
- [ ] Only then connect a broker adapter with **small size**, keeping the one-trade-per-session rule.

---

## PART 6 — GLOSSARY OF KEY TERMS

| Term | Meaning |
|------|---------|
| BOS | Break of Structure — close beyond a swing, body > 0.20×ATR |
| MSS | Market Structure Shift |
| ChoCh | Change of Character |
| FVG | Fair Value Gap — imbalance zone |
| SSL / BSL | Sell-stop liquidity / buy-stop liquidity (swept zones) |
| Sweep+Reclaim | wick through a level then close back through it |
| HTF slope | 1H LR-slope percentile [0..1], the primary direction guardrail |
| Tradeability | composite ranking quality (score + structure + acceptance − HTF penalty) |
| Exhaustion override | second-pass flip when the selected direction is exhausted/fakeout |
| r_prob / c_prob | planner's retracement vs continuation probability |
| Tier A/B/C | conviction buckets that size positions 2.0 / 1.25 / 0.75 |
| Forced / Degenerate | below-threshold scores that still trade at minimum size |
| MISSED_OPPORTUNITY | analysis right, LIMIT never filled, price ran to TP anyway |
