#!/usr/bin/env python3
"""Inspect raw JSONL structure: what's in trade-level dict vs snapshot detail dicts."""
import json
from pathlib import Path

FPATH = Path("trading_engine/results/micro_backtest_2024-08-26_to_2024-09-18.jsonl")
recs = [json.loads(l) for l in open(FPATH, encoding="utf-8")]

t = recs[1]  # 08-27
print("TOP-LEVEL keys:", sorted(t.keys()))
print()
print("trade sweep_type:", repr(t.get("sweep_type")), "| sweep_reclaim:", repr(t.get("sweep_reclaim")))
print("trade sub_classifier:", repr(t.get("sub_classifier")), "| main_regime:", repr(t.get("main_regime")))
print("trade htf_slope:", repr(t.get("htf_slope")))
print()

sel = t["selected_bar"]
for s in t["full_snapshots"]:
    if s.get("bar_idx") == sel:
        det = s.get("detail", {})
        print("SNAPSHOT detail keys:", sorted(det.keys()))
        print("snapshot sweep_type:", repr(det.get("sweep_type")), "| sweep_reclaim:", repr(det.get("sweep_reclaim")))
        print("snapshot sub_classifier:", repr(det.get("sub_classifier")), "| main_regime:", repr(det.get("main_regime")))
        print("snapshot htf_slope:", repr(det.get("htf_slope")))
        print("snapshot has 'sweep' keys:", [k for k in det.keys() if "sweep" in k])
        print()
        print("FULL snapshot detail:")
        for k, v in det.items():
            print(f"  {k} = {v}")
        break

print()
top = t.get("scorer_snapshot_top", [])
for c in top[:2]:
    print("TOP cand bar:", c.get("bar_idx"), "dir:", c.get("direction"), "score:", c.get("score"))
    print("  TOP cand detail keys:", sorted(c.get("detail", {}).keys()))
