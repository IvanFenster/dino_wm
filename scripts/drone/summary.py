#!/usr/bin/env python
"""[ARPL-WM] One table of all collection tasks of a drone dataset, from <out>/summary/*.json
(written at the end of every scripts/drone/collect.py job), plus totals and the pose grid.
    python scripts/drone/summary.py --out $WM/data/drone_v1
New for this fork.
"""
import argparse
import glob
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
args = p.parse_args()

rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.out, "summary", "*.json")))]
if not rows:
    raise SystemExit(f"no summaries in {args.out}/summary yet")
print(f"{'split':13s} {'room':>4s} {'first':>5s} {'eps':>7s} {'coll%':>6s} {'steps':>6s} {'s/step':>7s} {'min':>5s} {'GB':>5s}  outcomes")
tot = {"eps": 0, "steps": 0, "gb": 0.0, "hours": 0.0}
for r in rows:
    flag = "" if r["episodes"] == r["expected"] else "  <- INCOMPLETE, resubmit"
    print(f"{r['split']:13s} {r['room']:4d} {r['first']:5d} {r['episodes']:3d}/{r['expected']:<3d} {100 * r['collision_rate']:6.0f} "
          f"{r['mean_steps']:6.0f} {r['mean_seconds_per_step']:7.3f} {r['task_wall_seconds'] / 60:5.0f} {r['raw_gb']:5.2f}  "
          f"{r['outcomes']}{flag}")
    tot["eps"] += r["episodes"]; tot["steps"] += r["total_steps"]; tot["gb"] += r["raw_gb"]; tot["hours"] += r["task_wall_seconds"] / 3600
print(f"\n{len(rows)} tasks, {tot['eps']} episodes, {tot['steps'] / 1e3:.0f}k steps, {tot['gb']:.1f} GB raw, "
      f"{tot['hours']:.1f} GPU-hours in the last runs (~{7.34 * tot['hours']:.0f} SU)")
commits = sorted({r["git_commit"][:7] for r in rows})
print("git commits:", commits, "" if len(commits) == 1 else " <- MIXED: tasks ran on different code")
for f in sorted(glob.glob(os.path.join(args.out, "posegrid", "*.npz"))):
    print("pose grid:", os.path.basename(f), f"{os.path.getsize(f) / 1e9:.2f} GB")
