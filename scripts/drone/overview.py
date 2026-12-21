#!/usr/bin/env python
"""[ARPL-WM] Overview of a collected drone dataset: what is there, numbers, and samples to show people.

Reads the raw episodes (<out>/raw/<split>/room<R>_ep<E>.npz), the packed train set and the pose grid, and
writes everything into <out>/overview/ (or --dest):
  overview.md            tables: totals, per split, per mode, outcomes, collisions, goal visibility,
                         planning success, episode length, speed, actions, margins; packed set; pose grid
  stats.json             the same numbers, machine readable
  tracks_<split>.png     every flown track of a split on the room map, colored by mode
  coverage_train.png     how evenly train covers the room (frames per cell, headings seen per cell)
  episodes_<mode>.png    top-down plots of sample episodes (planned path, flown track, goals, collision)
  frames_<mode>.png      RGB and depth filmstrips of the same sample episodes
  distributions.png      episode length, cruise speed, flown speed, closest approach, planner margin
  actions.png            action histograms per mode (forward, left, up, yaw rate)
  gallery_<split>.png    many random single frames (RGB above, depth below) from train and heldout
  goal_views.png         plan_visible / plan_hidden: start view and the goal seen from 8 headings
  newrooms.png           the 10 new rooms with one flight and one view each
  posegrid.png           pose grid: a few places from 8 headings
  videos/*.mp4           sample flights, RGB | depth side by side, 10 fps (GIF if ffmpeg is missing)

    cd ~/dino_wm && python scripts/drone/overview.py --out $WM/data/drone_v1
Only reads labels for the statistics (fast); images are read for the samples only. Needs no GPU.
New for this fork.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from drone_sim.collect import MODES, SPLITS, load_episode  # noqa: E402
from drone_sim.room import Room, RoomConfig  # noqa: E402
from drone_sim.viz import MODE_COLORS, episode_video_frames, plot_episode  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, help="dataset root (has raw/, packed/, posegrid/)")
p.add_argument("--dest", default=None, help="where to write the overview (default <out>/overview)")
p.add_argument("--samples", type=int, default=6, help="sample episodes per mode for plots and filmstrips")
p.add_argument("--videos", type=int, default=3, help="sample videos per mode (train) and per plan split")
p.add_argument("--gallery", type=int, default=48, help="random frames in gallery_<split>.png (RGB and depth)")
p.add_argument("--seed", type=int, default=0, help="which samples are picked")
args = p.parse_args()

dest = args.dest or os.path.join(args.out, "overview")
os.makedirs(os.path.join(dest, "videos"), exist_ok=True)
rng = np.random.default_rng(args.seed)
FILE_RE = re.compile(r"room(\d+)_ep(\d+)\.npz$")
t_start = time.time()
_rooms = {}


def room_for(seed):
    if seed not in _rooms:
        _rooms[seed] = Room(RoomConfig.dataset_v1(seed))
    return _rooms[seed]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def yaw_of(s):
    w, x, y, z = s[:, 3], s[:, 4], s[:, 5], s[:, 6]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ---------------------------------------------------------------- read labels of every episode
eps = defaultdict(list)       # split -> list of dicts (meta + a few arrays, no images)
for split in SPLITS:
    files = sorted(glob.glob(os.path.join(args.out, "raw", split, "room*_ep*.npz")))
    for i, f in enumerate(files):
        try:
            ep = load_episode(f, frames=False)
        except Exception as e:   # a half-copied or broken file: report it, keep going
            print("could not read", f, e)
            continue
        r, k = map(int, FILE_RE.search(f).groups())
        eps[split].append({"file": f, "room": r, "k": k, "meta": ep["meta"], "state": ep["state"],
                           "action": ep["action"], "policy": ep["policy"], "collision": ep["collision"]})
        if i % 500 == 499:
            print(f"{split}: read {i + 1}/{len(files)} ({time.time() - t_start:.0f} s)", flush=True)
    if files:
        print(f"{split}: {len(eps[split])} episodes", flush=True)
if not eps:
    raise SystemExit(f"no episodes in {args.out}/raw/<split>/")

stats = {"dataset": args.out, "made_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "splits": {}}
md = [f"# Drone dataset overview\n\nDataset: `{args.out}`, made {stats['made_utc']} UTC.\n"]

# ---------------------------------------------------------------- what one episode is
any_ep = next(iter(eps.values()))[0]
m0 = any_ep["meta"]
env, ecfg = m0.get("env", {}), m0.get("episode", {})
md.append("## What one episode is\n")
md.append(
    f"- Drone flies in a {m0['room']['size_x']:.0f} x {m0['room']['size_y']:.0f} m room with "
    f"{m0['room']['num_pillars']} pillars and patterned walls, at a fixed {ecfg.get('altitude', 1.5)} m altitude.\n"
    f"- Camera: forward-looking, level (follows yaw only), {env.get('image_size', '?')} px, RGB + depth (meters). "
    f"10 Hz, up to {ecfg.get('max_steps', 150)} actions (15 s) per episode.\n"
    "- Action (4): forward, left, up, yaw rate in [-1, 1], heading frame. State (13): position, quaternion "
    "(w,x,y,z), linear and angular velocity.\n"
    "- Per frame labels: current goal, straight and path (geodesic) distance to it, goal visible / in view, "
    "distance to the nearest surface. Per action: executed and expert action, follower or random, collision.\n"
    "- Modes: **planned** (A* path to a goal, followed with action noise; a new goal after each one reached), "
    "**detour** (planned, with 1-3 s random segments, then re-plan: recovery data), **explore** (smooth random "
    "actions with obstacle avoidance, no goal). 25% of planned/detour flights fly sideways (keep heading).\n"
    f"- A collision ends the episode {ecfg.get('post_collision_steps', 5)} steps later.\n")

# ---------------------------------------------------------------- totals and per split
md.append("## Splits\n")
rows, tot = [], Counter()
for split, (_, n_exp, what) in SPLITS.items():
    E = eps.get(split, [])
    if not E:
        rows.append([split, f"0 / {n_exp * (10 if split == 'newrooms' else 1)}", "-", "-", "-", "-", "-", what])
        continue
    n = len(E)
    steps = sum(e["meta"]["steps"] for e in E)
    coll = sum(e["meta"]["any_collision"] for e in E)
    rooms = sorted({e["room"] for e in E})
    expected = n_exp * (10 if split == "newrooms" else 1)
    tot["episodes"] += n; tot["steps"] += steps; tot["frames"] += steps + n; tot["coll"] += coll
    stats["splits"][split] = {"episodes": n, "expected": expected, "steps": steps, "collisions": coll,
                              "rooms": rooms, "modes": dict(Counter(e["meta"]["mode"] for e in E)),
                              "outcomes": dict(Counter(e["meta"]["outcome"] for e in E))}
    rows.append([split, f"{n} / {expected}" + ("" if n == expected else " **missing**"), f"{steps:,}",
                 f"{steps / 10 / 60:.0f} min", f"{steps / n:.0f}", pct(coll, n),
                 ", ".join(f"{k} {v}" for k, v in sorted(Counter(e["meta"]["mode"] for e in E).items())), what])
md.append(table(["split", "episodes", "actions", "flight time", "mean len", "collided", "modes", "what for"], rows))
raw_gb = sum(os.path.getsize(e["file"]) for E in eps.values() for e in E) / 1e9
md.append(f"\n**Total:** {tot['episodes']:,} episodes, {tot['steps']:,} actions ({tot['frames']:,} frames, "
          f"{tot['steps'] / 36000:.1f} h of flight), {pct(tot['coll'], tot['episodes'])} with a collision, "
          f"{raw_gb:.1f} GB raw.\n")
stats["total"] = {**tot, "raw_gb": raw_gb}

# ---------------------------------------------------------------- per mode (train + heldout + newrooms)
md.append("## By mode\n")
rows = []
for split in ("train", "heldout", "newrooms"):
    for mode in MODES:
        E = [e for e in eps.get(split, []) if e["meta"]["mode"] == mode]
        if not E:
            continue
        M = [e["meta"] for e in E]
        n = len(M)
        oc = Counter(m["outcome"] for m in M)
        side = [m["sideways"] for m in M if m["sideways"] is not None]
        legs = np.mean([m["legs_reached"] for m in M])
        vis = [m["goal_visible_start"] for m in M if m["goal_visible_start"] is not None]
        rows.append([split, mode, n, f"{np.mean([m['steps'] for m in M]):.0f}",
                     ", ".join(f"{k} {pct(v, n)}" for k, v in oc.most_common()),
                     f"{legs:.1f}" if mode != "explore" else "-",
                     pct(sum(side), len(side)) if mode != "explore" and side else "-",
                     pct(sum(vis), len(vis)) if vis else "-",
                     f"{100 * np.mean([m['random_fraction'] for m in M]):.0f}%",
                     f"{np.median([m['min_clearance_m'] for m in M]):.2f}"])
md.append(table(["split", "mode", "episodes", "mean len", "outcomes", "goals reached / ep", "sideways",
                 "goal visible at start", "random steps", "median closest approach (m)"], rows))
md.append("\nOutcomes: success = first goal reached, timeout = not reached in 15 s, complete = explore flight "
          "without collision, collision = hit something (episode cut 0.5 s later).\n")

# ---------------------------------------------------------------- planning tasks
P = [s for s in ("plan_visible", "plan_hidden", "plan_free") if eps.get(s)]
if P:
    md.append("## Planning tasks (evaluation start/goal pairs)\n")
    rows = []
    for split in P:
        M = [e["meta"] for e in eps[split]]
        n = len(M)
        d = [m["legs"][0]["path_length_m"] for m in M]
        straight = [m["legs"][0]["straight_m"] for m in M]
        reach = [m["leg0_reached_step"] for m in M if m["leg0_reached_step"] is not None]
        clean = sum(m["leg0_reached"] and (m["first_collision_step"] is None
                                           or m["leg0_reached_step"] <= m["first_collision_step"]) for m in M)
        rows.append([split, n, pct(clean, n), pct(sum(m["leg0_reached"] for m in M), n),
                     pct(sum(m["any_collision"] for m in M), n),
                     pct(sum(bool(m["goal_visible_start"]) for m in M), n), f"{np.mean(straight):.1f}",
                     f"{np.mean(d):.1f}",
                     f"{np.mean(reach) / 10:.1f} s" if reach else "-"])
    md.append(table(["split", "pairs", "reached goal before any collision", "reached goal (any time)", "collided (any time)", "goal visible at start",
                     "straight dist (m)", "planned path (m)", "expert time to goal"], rows))
    md.append("\nThe expert is A* + the path follower with action noise, flying from the start for 15 s. After reaching "
              "the first goal it flies on to new goals, so a collision can come after the goal was reached. This is a "
              "reference for how hard the pairs are, not an upper bound: a planner without noise can do better. Each "
              "pair also stores the goal image seen from 8 headings (goal_views.png).\n")

# ---------------------------------------------------------------- distributions and actions
TR = eps.get("train") or next(iter(eps.values()))
fig, axes = plt.subplots(1, 5, figsize=(22, 3.8))
dist_rows = []
for mode in MODES:
    E = [e for e in TR if e["meta"]["mode"] == mode]
    if not E:
        continue
    c = MODE_COLORS[mode]
    sp = np.concatenate([np.linalg.norm(e["state"][:, 7:9], axis=1) for e in E])
    vals = [[e["meta"]["steps"] for e in E], [e["meta"]["cruise_speed"] for e in E if e["meta"]["cruise_speed"]],
            sp, [e["meta"]["min_clearance_m"] for e in E], [e["meta"]["clearance"] for e in E]]
    for ax, v in zip(axes, vals):
        if len(v):
            ax.hist(v, bins=30, alpha=0.5, color=c, label=mode, density=True)
    dist_rows.append([mode, f"{np.mean(sp):.2f}", f"{np.percentile(sp, 95):.2f}", f"{sp.max():.2f}"])
for ax, t in zip(axes, ["episode length (actions)", "cruise speed drawn (m/s)", "flown speed per frame (m/s)",
                        "closest approach to a surface (m)", "planner margin drawn (m)"]):
    ax.set_title(t); ax.legend(fontsize=8)
plt.tight_layout(); fig.savefig(os.path.join(dest, "distributions.png"), dpi=110); plt.close(fig)

names = ["forward", "left", "up", "yaw rate"]
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
act_rows = []
for mode in MODES:
    E = [e for e in TR if e["meta"]["mode"] == mode]
    if not E:
        continue
    A = np.concatenate([e["action"] for e in E])
    for i, ax in enumerate(axes):
        ax.hist(A[:, i], bins=np.linspace(-1, 1, 81), alpha=0.5, color=MODE_COLORS[mode], label=mode, density=True)
    for i in range(4):
        act_rows.append([mode, names[i], f"{A[:, i].mean():+.2f}", f"{A[:, i].std():.2f}", f"{A[:, i].min():+.2f}",
                         f"{A[:, i].max():+.2f}", pct((np.abs(A[:, i]) > 0.5).sum(), len(A))])
for ax, t in zip(axes, names):
    ax.set_title(f"action: {t}"); ax.set_yscale("log"); ax.legend(fontsize=8)
plt.tight_layout(); fig.savefig(os.path.join(dest, "actions.png"), dpi=110); plt.close(fig)
md.append("## Speeds and actions (train)\n")
md.append(table(["mode", "mean speed (m/s)", "95th pct", "max"], dist_rows))
md.append("\n" + table(["mode", "action", "mean", "std", "min", "max", "|a| > 0.5"], act_rows))
md.append("\nAction 1.0 = about 3 m/s, so flights at 0.6-1.5 m/s use roughly +-0.5: a planner should clip there. "
          "Figures: ![](distributions.png) ![](actions.png)\n")

# ---------------------------------------------------------------- maps: all tracks, coverage
md.append("## Where the drone flew\n")
for split in ("train", "heldout"):
    E = eps.get(split)
    if not E:
        continue
    room = room_for(0)
    fig, ax = plt.subplots(figsize=(8, 8))
    room.plot(ax=ax, title=f"{split}: {len(E)} flown tracks (blue planned, orange detour, purple explore)")
    for e in E:
        ax.plot(e["state"][:, 0], e["state"][:, 1], color=MODE_COLORS[e["meta"]["mode"]],
                lw=0.4, alpha=max(0.05, min(0.6, 30 / len(E))))
    fig.savefig(os.path.join(dest, f"tracks_{split}.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    md.append(f"![](tracks_{split}.png)\n")
if eps.get("train"):
    from drone_sim.viz import coverage_map
    fig, cov = coverage_map(room_for(0), [e["state"] for e in eps["train"]], title="train")
    fig.savefig(os.path.join(dest, "coverage_train.png"), dpi=110); plt.close(fig)
    stats["coverage_train"] = cov
    md.append(f"Train covers {100 * cov['visited_fraction']:.0f}% of the free 0.5 m cells; "
              f"{100 * cov['six_headings_fraction']:.0f}% of them are seen from 6 or more of 8 headings. "
              "![](coverage_train.png)\n")


# ---------------------------------------------------------------- sample episodes: maps, filmstrips, videos
def pick(E, n):
    """n episodes: about half that ended well and half with a collision (when there are any), random otherwise."""
    good = [e for e in E if not e["meta"]["any_collision"]]
    bad = [e for e in E if e["meta"]["any_collision"]]
    nb = min(len(bad), n // 2 if len(good) >= n - n // 2 else n - len(good))
    out = [good[i] for i in rng.choice(len(good), n - nb, replace=False)] if n - nb else []
    out += [bad[i] for i in rng.choice(len(bad), nb, replace=False)] if nb else []
    return out


def filmstrip(ax_rgb, ax_d, ep, n=6, max_depth=20.0):
    ts = np.linspace(0, len(ep["rgb"]) - 1, n).astype(int)
    rgb = np.concatenate([ep["rgb"][t] for t in ts], axis=1)
    d = np.concatenate([ep["depth"][t].astype(np.float32) for t in ts], axis=1)
    ax_rgb.imshow(rgb); ax_d.imshow(np.clip(d, 0, max_depth), cmap="viridis", vmin=0, vmax=max_depth)
    S = ep["rgb"].shape[1]
    for i, t in enumerate(ts):
        ax_rgb.text(i * S + 3, 12, f"t={t / 10:.1f}s", color="w", fontsize=7, bbox=dict(fc="k", alpha=0.4, lw=0))
    for a in (ax_rgb, ax_d):
        a.set_xticks([]); a.set_yticks([])


def save_video(ep, path):
    """MP4 through imageio's ffmpeg plugin (pip install imageio-ffmpeg); GIF at 10 fps when that is missing."""
    frames = episode_video_frames(ep)
    try:
        import imageio.v2 as iio
        iio.mimsave(path, frames, format="FFMPEG", fps=10, macro_block_size=1)
        return path
    except Exception as e:
        from PIL import Image
        gif = os.path.splitext(path)[0] + ".gif"
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(gif, save_all=True, append_images=ims[1:], duration=100, loop=0)
        if not getattr(save_video, "warned", False):
            print(f"no MP4 writer ({type(e).__name__}), writing GIFs; for MP4: pip install imageio-ffmpeg")
            save_video.warned = True
        return gif


sample_split = "train" if eps.get("train") else next(iter(eps))
md.append(f"## Sample episodes ({sample_split})\n")
videos = []
for mode in MODES:
    E = [e for e in eps[sample_split] if e["meta"]["mode"] == mode]
    if not E:
        continue
    S = [dict(load_episode(e["file"]), file=e["file"]) for e in pick(E, min(args.samples, len(E)))]
    n = len(S)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.4), squeeze=False)
    for ax, ep in zip(axes[0], S):
        plot_episode(room_for(ep["meta"]["room"]["seed"]), ep, ax=ax)
        ax.set_xlabel(os.path.basename(ep["file"]), fontsize=8)
    fig.suptitle(f"{mode}: green = start, star = goal (gold reached), dashed = planned path, "
                 "dotted red = random steps, x = collision", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(dest, f"episodes_{mode}.png"), dpi=100); plt.close(fig)
    fig, axes = plt.subplots(2 * n, 1, figsize=(15, 5.2 * n), squeeze=False)
    for i, ep in enumerate(S):
        filmstrip(axes[2 * i, 0], axes[2 * i + 1, 0], ep)
        m = ep["meta"]
        axes[2 * i, 0].set_title(f"{os.path.basename(ep['file'])} | {mode} | {m['outcome']} | {m['steps']} steps"
                                 f"{' | sideways' if m['sideways'] else ''}", fontsize=9)
    axes[-1, 0].set_xlabel("top: RGB, bottom: depth (0-20 m, yellow = far)")
    plt.tight_layout(); fig.savefig(os.path.join(dest, f"frames_{mode}.png"), dpi=90); plt.close(fig)
    md.append(f"### {mode}\n![](episodes_{mode}.png)\n![](frames_{mode}.png)\n")
    for ep in (S[:args.videos - 1] + S[-1:] if args.videos else []):   # last sample: a collision, if any
        name = f"{sample_split}_{mode}_{ep['meta']['outcome']}_{os.path.basename(ep['file'])[:-4]}.mp4"
        videos.append(save_video(ep, os.path.join(dest, "videos", name)))
    print(f"samples for {mode} done ({time.time() - t_start:.0f} s)", flush=True)

# ---------------------------------------------------------------- galleries of random frames
for split in ("train", "heldout", "newrooms"):
    E = eps.get(split)
    if not E or not args.gallery:
        continue
    lens = np.array([e["meta"]["steps"] + 1 for e in E])
    picks = defaultdict(list)                   # file -> frame indices, frames drawn uniformly over the split
    for g in rng.choice(lens.sum(), min(args.gallery, lens.sum()), replace=False):
        i = int(np.searchsorted(np.cumsum(lens), g, side="right"))
        picks[i].append(int(g - (np.cumsum(lens)[i - 1] if i else 0)))
    tiles = []
    for i, ts in picks.items():
        with np.load(E[i]["file"]) as f:
            rgb, dep = f["rgb"], f["depth"]
            tiles += [(rgb[t], dep[t].astype(np.float32), E[i]["meta"]["mode"], t) for t in ts]
    order = rng.permutation(len(tiles))
    cols = 8
    rows_ = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(2 * rows_, cols, figsize=(2.2 * cols, 4.6 * rows_), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    for n, j in enumerate(order):
        rgb, dep, mode, t = tiles[j]
        r, c = 2 * (n // cols), n % cols
        axes[r, c].imshow(rgb); axes[r, c].set_title(f"{mode}, t={t / 10:.1f}s", fontsize=7)
        axes[r + 1, c].imshow(np.clip(dep, 0, 20), cmap="viridis", vmin=0, vmax=20)
    fig.suptitle(f"{split}: {len(tiles)} random frames (RGB, depth below it, 0-20 m)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(os.path.join(dest, f"gallery_{split}.png"), dpi=90); plt.close(fig)
    md.append(f"## Random frames ({split})\n![](gallery_{split}.png)\n")
    print(f"gallery {split} done ({time.time() - t_start:.0f} s)", flush=True)

# ---------------------------------------------------------------- goal views of planning tasks
GV = [s for s in ("plan_visible", "plan_hidden") if eps.get(s)]
if GV:
    fig, axes = plt.subplots(2 * len(GV), 9, figsize=(20, 4.6 * len(GV)), squeeze=False)
    for r, split in enumerate(GV):
        e = eps[split][int(rng.integers(len(eps[split])))]
        ep = load_episode(e["file"])
        for row, key, kw in ((2 * r, "rgb", {}), (2 * r + 1, "depth", dict(cmap="viridis", vmin=0, vmax=20))):
            axes[row, 0].imshow(ep[key][0].astype(np.float32) if key == "depth" else ep[key][0], **kw)
            axes[row, 0].set_title(f"{split}\nstart view" if key == "rgb" else "", fontsize=9)
            for j in range(min(8, len(ep["goal_views_yaw"]))):
                im = ep[f"goal_views_{key}"][j]
                axes[row, j + 1].imshow(im.astype(np.float32) if key == "depth" else im, **kw)
                if key == "rgb":
                    axes[row, j + 1].set_title(f"goal, yaw {np.degrees(ep['goal_views_yaw'][j]):.0f} deg", fontsize=9)
        for v in range(9):
            axes[2 * r, v].axis("off"); axes[2 * r + 1, v].axis("off")
        if args.videos:
            videos.append(save_video(ep, os.path.join(dest, "videos", f"{split}_{os.path.basename(e['file'])[:-4]}.mp4")))
    plt.tight_layout(); fig.savefig(os.path.join(dest, "goal_views.png"), dpi=90); plt.close(fig)
    md.append("## Goal images of the planning tasks\n![](goal_views.png)\n")

# ---------------------------------------------------------------- new rooms
NR = eps.get("newrooms")
if NR:
    rooms = sorted({e["room"] for e in NR})
    fig, axes = plt.subplots(2, len(rooms), figsize=(3.3 * len(rooms), 7), squeeze=False)
    for c, r in enumerate(rooms):
        E = [e for e in NR if e["room"] == r and e["meta"]["mode"] == "planned"] or [e for e in NR if e["room"] == r]
        ep = load_episode(E[int(rng.integers(len(E)))]["file"])
        plot_episode(room_for(r), ep, ax=axes[0, c], title=f"room {r}")
        axes[0, c].set_xticks([]); axes[0, c].set_yticks([])
        for t in axes[0, c].texts:
            t.set_visible(False)
        axes[1, c].imshow(ep["rgb"][len(ep["rgb"]) // 2]); axes[1, c].axis("off")
    plt.tight_layout(); fig.savefig(os.path.join(dest, "newrooms.png"), dpi=90); plt.close(fig)
    md.append(f"## New rooms (generalization checks)\n{len(rooms)} rooms, {len(NR)} episodes. ![](newrooms.png)\n")

# ---------------------------------------------------------------- pose grid
for f in sorted(glob.glob(os.path.join(args.out, "posegrid", "room*.npz"))):
    with np.load(f) as g:
        xy, yaws = g["xy"], g["yaws"]
        Pn, H = len(xy), len(yaws)
        idx = np.sort(rng.choice(Pn, min(4, Pn), replace=False))
        hs = np.arange(0, H, max(1, H // 8))[:8]
        rgb = g["rgb"]                                  # loads the whole array once
        fig, axes = plt.subplots(len(idx), len(hs), figsize=(2.2 * len(hs), 2.4 * len(idx)), squeeze=False)
        for r, i in enumerate(idx):
            for c, h in enumerate(hs):
                axes[r, c].imshow(rgb[i, h]); axes[r, c].axis("off")
                axes[r, c].set_title(f"({xy[i, 0]:.1f}, {xy[i, 1]:.1f}) {np.degrees(yaws[h]):.0f} deg", fontsize=7)
        plt.tight_layout(); fig.savefig(os.path.join(dest, "posegrid.png"), dpi=90); plt.close(fig)
        del rgb
    gb = os.path.getsize(f) / 1e9
    stats["posegrid"] = {"file": f, "positions": int(Pn), "headings": int(H), "views": int(Pn * H), "gb": gb}
    md.append(f"## Pose grid\n`{os.path.basename(f)}`: {Pn} places x {H} headings = {Pn * H:,} views "
              f"(no flying, for encoder checks), {gb:.1f} GB. ![](posegrid.png)\n")

# ---------------------------------------------------------------- packed train set
for info_f in sorted(glob.glob(os.path.join(args.out, "packed", "*", "dataset_info.json"))):
    info = json.load(open(info_f))
    name = os.path.basename(os.path.dirname(info_f))
    stats.setdefault("packed", {})[name] = {k: info.get(k) for k in ("n_episodes", "total_frames", "modes", "outcomes",
                                                                      "rooms", "packed_utc")}
    md.append(f"## Packed set `packed/{name}` (what DINO-WM loads)\n{info['n_episodes']} episodes, "
              f"{info['total_frames']:,} frames, modes {info['modes']}, outcomes {info['outcomes']}, "
              f"packed {info.get('packed_utc')} UTC.\n")

md.append("## Videos\n" + "\n".join(f"- `videos/{os.path.basename(v)}`" for v in videos) + "\n")
md.append(f"\n_Made by scripts/drone/overview.py in {time.time() - t_start:.0f} s._\n")
with open(os.path.join(dest, "overview.md"), "w") as fh:
    fh.write("\n".join(md))
with open(os.path.join(dest, "stats.json"), "w") as fh:
    json.dump(stats, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"\nwrote {dest}/overview.md, {len(os.listdir(dest)) - 1} figures/files and {len(videos)} videos "
      f"in {time.time() - t_start:.0f} s")
