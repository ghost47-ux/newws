"""Dump full detail for regression trades in the current (r2/ITER_34) results."""
import json

PATH = "trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl"
recs = [json.loads(l) for l in open(PATH, encoding="utf-8")]

print("=== ALL TRADES (current results) ===")
for r in sorted(recs, key=lambda x: x.get("trade_date", "")):
    sim = r.get("simulation", {})
    p = r.get("execution_plan", {})
    print("%-10s %-5s bar=%-4s exec=%-6s out=%-14s pnl=%8.2f fl=%-5s det=%-5s tier=%s"
          % (r.get("trade_date", ""), r.get("direction"), r.get("selected_bar"),
             p.get("execution_type"), sim.get("outcome"), sim.get("pnl", 0),
             r.get("exhaustion_flipped"), r.get("exhaustion_detected"),
             r.get("setup_tier")))

print()
print("=== REGRESSION DETAIL ===")
for r in recs:
    d = r.get("trade_date", "")
    if d not in ("2024-08-26", "2024-09-06", "2024-09-11"):
        continue
    sel = r.get("selected_bar")
    det = None
    for s in r.get("full_snapshots", []):
        if s.get("bar_idx") == sel:
            det = s.get("detail", {})
            break
    sim = r.get("simulation", {})
    p = r.get("execution_plan", {})
    print("---", d, r.get("direction"), "bar", sel)
    print("  exec:", p.get("execution_type"), "r=%.3f c=%.3f L=%.3f M=%.3f S=%.3f"
          % (p.get("retracement_prob", 0), p.get("continuation_prob", 0),
             p.get("limit_score", 0), p.get("market_score", 0), p.get("stop_score", 0)))
    print("  sim:", sim.get("outcome"), "pnl=%.2f mfe=%.2f mae=%.2f" % (sim.get("pnl", 0), sim.get("mfe", 0), sim.get("mae", 0)))
    if det:
        print("  det: struct=%s mom=%s exp=%s sweep=%s reclaim=%s"
              % (det.get("struct_label"), det.get("momentum_label"),
                 det.get("expansion_label"), det.get("sweep_type"), det.get("sweep_reclaim")))
        print("  det: rej_l=%.2f rej_s=%.2f acc_l=%.2f acc_s=%.2f htf=%.3f timing=%.2f"
              % (det.get("rejection_long", 0), det.get("rejection_short", 0),
                 det.get("acceptance_long", 0), det.get("acceptance_short", 0),
                 det.get("htf_slope", 0), det.get("timing", 0)))
        print("  det: sub=%s reg=%s score=%.3f tr=%.3f"
              % (det.get("sub_classifier"), det.get("main_regime"),
                 det.get("score", 0), det.get("tradeability", 0)))
    # top candidates
    top = r.get("scorer_snapshot_top", [])
    print("  top cands:", [(c.get("bar_idx"), c.get("direction"), round(c.get("score", 0), 3),
                            c.get("tradeability", 0)) for c in top][:5])
    print("  sweep_reclaim_used:", r.get("sweep_reclaim_bonus"), "exh_cond:", r.get("_exhaustion_cond"))
