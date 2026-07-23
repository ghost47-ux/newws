# Handover — trading_project

**Project Aim**

This repository contains an analysis + execution micro backtesting framework focused
on XAU/USD. The analysis engine identifies high-probability trade opportunities
and the execution planner chooses the entry method (MARKET, LIMIT, STOP) that
optimises expected value while controlling entry risk.

**Where to look**

- Core engine: [trading_project/trading_engine/execution.py](trading_project/trading_engine/execution.py)
- Micro validation runner: [trading_project/micro_backtest.py](trading_project/micro_backtest.py)
- Results: [trading_project/trading_engine/results/](trading_project/trading_engine/results/)
- Data cache: [trading_project/cache/](trading_project/cache/)

**What we've been doing**

- Run a deterministic 20-trade micro backtest for the period 2024-07-01 → 2025-03-31
  to validate execution changes.
- Iteratively patched `execution.py` to address empirical failure modes:
  - Added and tuned retracement/continuation estimators.
  - Penalised STOP in `TRENDING` regime and increased gating for shallow compression.
  - Adjusted LIMIT/ MARKET scoring for `COMPRESSION_SQUEEZE`, `BALANCED_ROTATION`,
    and `ACCELERATING` sub-classifiers.
  - Used `location_score`, squeeze persistence and sweep-reclaim signals to adjust
    STOP/LIMIT/ MARKET competitiveness.
- Per-trade counterfactual simulations were run to identify whether alternate
  execution types or different entry prices would have produced wins.

**Recent findings**

- After the most-recent changes there remain 9 losses in the 20-trade micro test.
  The loss set and quick diagnostics (dates):
  - 2024-07-01 — INSUFFICIENT_HISTORY (Tier B) — small timing/mis-entry on LIMIT.
  - 2024-07-02 — COMPRESSION_SQUEEZE (Tier B) — LIMIT filled then SL; best limit
    slightly different would reduce loss.
  - 2024-07-05 — COMPRESSION_SQUEEZE (Tier A) — STOP chosen; counterfactual LIMIT
    at a nearby level would TP (example candidate 2358.75).
  - 2024-07-09 — TRENDING (Tier C) — LIMIT entry filled; timing; small adjustments
    to limit level might help.
  - 2024-07-12 — TRENDING (Tier A) — LIMIT filled at worse level; complex timing.
  - 2024-07-17 — BALANCED_ROTATION (Tier B) — MARKET chosen; STOP at specific trigger
    would have hit TP in simulation.
  - 2024-07-20 — COMPRESSION_SQUEEZE (Tier B) — LIMIT entry; alternate limit closer
    to entry reduces loss vs MARKET.
  - 2024-07-22 — COMPRESSION_SQUEEZE (Tier A) — MARKET chosen; alternate limit
    would have reduced loss magnitude.
  - 2024-07-23 — BALANCED_ROTATION (Tier A) — MARKET filled then quick SL; STOP
    or a nearer limit had positive counterfactuals.

**What to continue from here (recommended next developer actions)**

Priority goals
- Eliminate the nine remaining losses in the micro test while preserving prior
  fixes (no regressions on previously improved cases).

Suggested approach (conservative, test-driven):
1. Re-run the micro backtest locally and reproduce the JSONL results file:

```bash
cd trading_project
python3 micro_backtest.py
```

2. Open the results file:

- trading_engine/results/micro_backtest_2024-07-01_to_2025-03-31.jsonl

3. Reproduce the per-trade counterfactual grid used during analysis (helper
   scripts in this session used the ExecutionPlanner + ExecutionBacktester). The
   quickest path: import ExecutionPlanner and ExecutionBacktester and run the
   per-trade simulation loop (see earlier analysis in the session logs).

4. For each loss trade, decide a policy change and validate by re-running the
   micro backtest plus counterfactual simulations:
   - If LIMIT/STOP would produce consistent wins in counterfactual simulations,
     tune the scoring weights in `_score_limit` / `_score_stop` to favour the
     winning execution class for similar feature patterns (use small weight deltas).
   - If best fix is an entry-price adjustment, adjust `_compute_entry_spec` for
     that execution type (e.g., retrace ATR multipliers, FVG/structural candidate
     selection order).
   - Prefer conservative gating (reduce false positives) rather than hard-coded
     exceptions that can regress other cases.

5. Run the micro backtest again and compare the CSV/JSONL. Iterate until the
   9 losses are resolved or the remaining set and rationale are documented.

Validation & testing
- Unit-testable pieces: `ExecutionPlanner._estimate_retracement_prob`,
  `_estimate_continuation_prob`, `_score_limit`, `_score_market`, `_score_stop`,
  and `_compute_entry_spec`. Add small unit tests (mock `df` rows) if possible.
- Always re-run `micro_backtest.py` after any scoring change — it is the final
  acceptance test for micro validation.

Known issues & caveats
- The MTF engine may skip when auxiliary cache files are missing; this is
  expected in the dev container if `attached_assets/cache/` files are absent.
- Perception stage emits DataFrame fragmentation warnings; not a correctness
  problem but slows repeated runs.

Contacts & session context
- Use the session transcript (copilot chat logs) for the exact diagnostic
  scripts and figures used during analysis. Look for the micro backtest JSONL
  referenced above for per-trade payloads.

Good luck — if you want, I can:
- run a focused patch for one or more of the nine loss cases and re-run the
  micro backtest, or
- produce per-trade suggested patches to `_score_limit`/`_score_stop`/`_compute_entry_spec`.
