#!/usr/bin/env python
"""[ARPL-WM] Collect drone dataset v1 episodes in one Genesis room (batch version of the notebook).

One process = one room and one range of episodes: building a Genesis scene is slow and the pillars are
fixed at build time. Episode k of a split is fully determined by (room seed, split, k), so shards can
run in parallel and a killed job can simply be resubmitted (existing episodes are skipped).

Splits (dataset v1 plan, see drone_sim.collect.SPLITS and slurm/drone_collect_v1.sbatch):
  train         room 0, 3000 episodes: 0-999 planned, 1000-1999 detour, 2000-2999 explore (mix chosen when packing)
  heldout       room 0, 300 episodes (100 per mode), never trained on: open-loop evaluation
  plan_visible  room 0, 100 planned, first goal visible at the start   } planning tasks; each also stores the
  plan_hidden   room 0, 100 planned, first goal hidden                 } first goal seen from 8 headings
  plan_free     room 0, 100 planned, drawn like train                  } (goal_views_*)
  newrooms      rooms 1-10, 30 each (4 planned, 4 detour, 2 explore per 10): new-room checks

    python scripts/drone/collect.py --out $WM/data/drone_v1 --split train --room-seed 0 --first 0 --episodes 100
    python scripts/drone/collect.py --pack --out $WM/data/drone_v1      # packs every split it finds;
        # train is packed with --mix (default planned=400,detour=400,explore=200) into packed/<--pack-name>
New for this fork.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from drone_sim.collect import SPLITS, EpisodeConfig, episode_plan, episode_rng, pack_dataset, run_episode, save_episode  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, help="dataset root: raw/<split>/, logs/, packed/<split>/")
p.add_argument("--split", choices=list(SPLITS), default="train")
p.add_argument("--room-seed", type=int, default=0)
p.add_argument("--first", type=int, default=0, help="first episode index of this shard")
p.add_argument("--episodes", type=int, default=10, help="number of episodes in this shard")
p.add_argument("--image-size", type=int, default=224)
p.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="auto",
               help="physics backend; rendering uses the GPU either way (see scripts/drone/bench_backend.py)")
p.add_argument("--max-steps", type=int, default=150)
p.add_argument("--noise", type=float, default=0.1)
p.add_argument("--pack", action="store_true", help="only pack raw/<split>/*.npz into packed/<split>/ and exit")
p.add_argument("--mix", default="planned=400,detour=400,explore=200",
               help="--pack: episodes per mode for the train pack (the rest of raw/train stays unused)")
p.add_argument("--pack-name", default="train", help="--pack: folder name for the train pack, e.g. train_442")
p.add_argument("--pack-splits", default=None, help="--pack: comma list of splits to pack (default: all found)")
p.add_argument("--goal-views", type=int, default=None, help="headings per goal view (default 8 for plan_* splits)")
args = p.parse_args()

if args.pack:
    mix = {k: int(v) for k, v in (x.split("=") for x in args.mix.split(","))}
    wanted = args.pack_splits.split(",") if args.pack_splits else list(SPLITS)
    for split in wanted:
        raw = os.path.join(args.out, "raw", split)
        if os.path.isdir(raw) and os.listdir(raw):
            name = args.pack_name if split == "train" else split
            info = pack_dataset(os.path.join(raw, "*.npz"), os.path.join(args.out, "packed", name),
                                mix=mix if split == "train" else None)
            print(name, json.dumps({k: info[k] for k in ("n_episodes", "total_frames", "modes", "outcomes",
                                                         "goal_visible_start", "rooms")}))
    sys.exit(0)

from drone_sim.egl import setup_gpu_rendering  # noqa: E402
setup_gpu_rendering()
import numpy as np  # noqa: E402
import torch  # noqa: E402

from drone_sim.room import RoomConfig  # noqa: E402

raw_dir = os.path.join(args.out, "raw", args.split)
os.makedirs(raw_dir, exist_ok=True)
os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
job = os.environ.get("SLURM_JOB_ID", "local")
task = os.environ.get("SLURM_ARRAY_TASK_ID", "")
log_path = os.path.join(args.out, "logs", f"{args.split}_room{args.room_seed:03d}_from{args.first:05d}_{job}{('_' + task) if task else ''}.jsonl")


def git(*a):
    try:
        return subprocess.check_output(["git", "-C", REPO, *a], text=True).strip()
    except Exception:
        return None


run_info = {
    "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "args": vars(args),
    "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "drone_sim", "scripts")),
    "slurm_job": job, "array_task": task, "node": platform.node(), "python": sys.version.split()[0],
    "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
try:
    import importlib.metadata as md
    run_info["genesis"] = md.version("genesis-world")
except Exception:
    pass

t_build = time.time()
from drone_sim.env import DroneFPVEnv  # noqa: E402

env = DroneFPVEnv(RoomConfig.dataset_v1(args.room_seed), image_size=args.image_size, backend=args.backend)
t0 = time.time(); env.render(); run_info["render_seconds_per_frame"] = time.time() - t0
run_info["build_seconds"] = time.time() - t_build
run_info["env"] = env.describe()
run_info["wall_patterns"] = env.room.wall_pattern_names
print(json.dumps(run_info, indent=1), flush=True)
with open(log_path, "a") as f:
    f.write(json.dumps({"run_info": run_info}) + "\n")
if run_info["render_seconds_per_frame"] > 0.3:
    print("WARNING: rendering looks CPU-bound (>0.3 s/frame). Check the [egl] line above.")

from drone_sim.collect import PLAN_SPLITS  # noqa: E402
goal_views = args.goal_views if args.goal_views is not None else (8 if args.split in PLAN_SPLITS else 0)
cfg = EpisodeConfig(max_steps=args.max_steps, noise_std=args.noise, goal_views=goal_views)
done = 0
for k in range(args.first, args.first + args.episodes):
    path = os.path.join(raw_dir, f"room{args.room_seed:03d}_ep{k:05d}.npz")
    if os.path.exists(path):
        continue
    mode, want_visible = episode_plan(args.split, k)
    rng = episode_rng(args.room_seed, args.split, k)   # episode k is reproducible on its own
    ep = run_episode(env, cfg, rng, mode=mode, want_visible=want_visible)
    ep["meta"].update(split=args.split, episode_index=k, slurm_job=job, git_commit=run_info["git_commit"])
    t_save = time.time()
    save_episode(ep, path)
    m = ep["meta"]
    row = {"episode": k, "file": os.path.basename(path), "save_seconds": time.time() - t_save,
           "bytes": os.path.getsize(path), **{x: m[x] for x in (
               "mode", "outcome", "steps", "goal_visible_start", "visibility_matched", "legs_reached",
               "any_collision", "random_fraction", "min_clearance_m", "cruise_speed", "seconds", "steps_per_second")}}
    with open(log_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    done += 1
    print(f"[{args.split} room {args.room_seed} ep {k}] {m['mode']:8s} {m['outcome']:9s} steps {m['steps']:3d} "
          f"visible {str(m['goal_visible_start']):5s} goals {m['legs_reached']} | {m['steps_per_second']:.1f} steps/s, "
          f"{row['bytes'] / 1e6:.1f} MB", flush=True)
print(f"done: {done} new episodes in {raw_dir}")

# One-line summary of this task's whole episode range (including episodes from earlier runs), for
# `python scripts/drone/summary.py --out $OUT`: one table row per task instead of reading every log.
metas = []
for k in range(args.first, args.first + args.episodes):
    path = os.path.join(raw_dir, f"room{args.room_seed:03d}_ep{k:05d}.npz")
    if os.path.exists(path):
        with np.load(path) as f:
            metas.append(json.loads(str(f["meta"])))
if metas:
    from collections import Counter
    steps = [m["steps"] for m in metas]
    summary = {
        "split": args.split, "room": args.room_seed, "first": args.first, "expected": args.episodes,
        "episodes": len(metas), "modes": dict(Counter(m["mode"] for m in metas)),
        "outcomes": dict(Counter(m["outcome"] for m in metas)),
        "collision_rate": float(np.mean([m["any_collision"] for m in metas])),
        "mean_steps": float(np.mean(steps)), "total_steps": int(sum(steps)),
        "sideways": int(sum(bool(m.get("sideways")) for m in metas)),
        "mean_seconds_per_step": float(np.mean([m["seconds"] / max(m["steps"], 1) for m in metas])),
        "task_wall_seconds": time.time() - t_build, "build_seconds": run_info["build_seconds"],
        "raw_gb": sum(os.path.getsize(os.path.join(raw_dir, f"room{args.room_seed:03d}_ep{k:05d}.npz"))
                      for k in range(args.first, args.first + args.episodes)
                      if os.path.exists(os.path.join(raw_dir, f"room{args.room_seed:03d}_ep{k:05d}.npz"))) / 1e9,
        "git_commit": run_info["git_commit"], "slurm_job": job, "array_task": task,
    }
    os.makedirs(os.path.join(args.out, "summary"), exist_ok=True)
    with open(os.path.join(args.out, "summary", f"{args.split}_room{args.room_seed:03d}_from{args.first:05d}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)
