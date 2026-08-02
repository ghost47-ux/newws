"""Compare ORIGINAL (pre-ITER_34) micro backtest vs CURRENT run — same 20-day window."""
import json, os, sys

WIN_PATHS = {
    "original": os.path.join(os.environ.get("TEMP", "/tmp"), "micro_BEFORE_ITER34.jsonl"),
    "current":  "trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl",
}

def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def outcome_of(r):
    return r.get("simulation", {}).get("outcome", "?")

def pnl_of(r):
    return float(r.get("simulation", {}).get("pnl", 0.0) or 0.0)

def exec_of(r):
    return r.get("execution_plan", {}).get("execution_type", "?")

def summarize(recs, label):
    n = len(recs)
    tp  = sum(1 for r in recs if outcome_of(r) == "TP")
    sl  = sum(1 for r in recs if outcome_of(r) == "SL")
    mis = sum(1 for r in recs if outcome_of(r) not in ("TP", "SL"))
    pnl = sum(pnl_of(r) for r in recs)
    # max drawdown on trade pnl sequence
    cum, peak, mdd = 0.0, 0.0, 0.0
    for r in sorted(recs, key=lambda x: x.get("trade_date", "")):
        cum += pnl_of(r)
        peak = max(peak, cum)
        mdd = min(mdd, cum - peak)
    wr = tp / n * 100 if n else 0.0
    print(f"\n===== {label} =====")
    print(f"  trades: {n}   TP: {tp}   SL: {sl}   missed/unfilled: {mis}")
    print(f"  win rate (TP/trades): {wr:.1f}%   (TP/traded: {tp/(tp+sl)*100:.1f}% of filled)")
    print(f"  total pnl: {pnl:+.2f}   avg/trade: {pnl/n:+.2f}   max drawdown: {mdd:+.2f}")
    return dict(n=n, tp=tp, sl=sl, mis=mis, pnl=pnl, mdd=mdd, wr=wr)

def main():
    orig = load(WIN_PATHS["original"])
    curr = load(WIN_PATHS["current"])
    print(f"original records: {len(orig)}   current records: {len(curr)}")

    print("\n================ TRADE-BY-TRADE ================")
    print(f"{'DATE':<11}{'':4}{'ORIGINAL':<28}{'':4}{'CURRENT':<28}")
    print(f"{'':<11}{'':4}{'dir/bar/exec/out/pnl':<28}{'':4}{'dir/bar/exec/out/pnl':<28}")
    o_map = {r.get("trade_date"): r for r in orig}
    c_map = {r.get("trade_date"): r for r in curr}
    all_dates = sorted(set(o_map) | set(c_map))
    for d in all_dates:
        o = o_map.get(d)
        c = c_map.get(d)
        def fmt(r):
            if r is None:
                return "  -- NO TRADE --"
            return f"{r.get('direction'):<5}/b{r.get('selected_bar'):<4}/{exec_of(r):<6}/{outcome_of(r):<10}/{pnl_of(r):+7.2f}"
        print(f"{d:<11}{'':4}{fmt(o):<28}{'':4}{fmt(c):<28}")

    so = summarize(orig, "ORIGINAL (pre-ITER_34)")
    sc = summarize(curr, "CURRENT (post-ITER_34)")
    print("\n================ DELTAS ================")
    print(f"  trades:     {so['n']} -> {sc['n']}  ({sc['n']-so['n']:+d})")
    print(f"  TP wins:    {so['tp']} -> {sc['tp']}  ({sc['tp']-so['tp']:+d})")
    print(f"  SL losses:  {so['sl']} -> {sc['sl']}  ({sc['sl']-so['sl']:+d})")
    print(f"  missed/unf: {so['mis']} -> {sc['mis']}  ({sc['mis']-so['mis']:+d})")
    print(f"  total pnl:  {so['pnl']:+.2f} -> {sc['pnl']:+.2f}  ({sc['pnl']-so['pnl']:+.2f})")
    print(f"  max DD:     {so['mdd']:+.2f} -> {sc['mdd']:+.2f}")
    print(f"  win rate:   {so['wr']:.1f}% -> {sc['wr']:.1f}%")

if __name__ == "__main__":
    main()
