#!/usr/bin/env python
"""[ARPL-WM] Pose grid: RGB-D views of a room on a regular grid of positions x headings, no flying.

For encoder diagnostics that need no world model: how does the embedding distance between two views
(DINOv2 on RGB, DeFM on depth, both) relate to their real distance, path distance and heading difference?
Positions every --spacing m (default 0.5) where the camera has at least --min-clearance m to every surface,
at the dataset flight height, --headings yaw angles each (default 16, every 22.5 degrees), level camera.

Output <out>/posegrid/room<R>.npz:
  rgb uint8 (P, H, S, S, 3) | depth float16 (P, H, S, S) meters | xy float32 (P, 2) | z float32
  yaws float32 (H,) | clearance float32 (P,) m to the nearest surface | meta json (room, env settings)
    python scripts/drone/render_views.py --out $WM/data/drone_v1 --room-seed 0
New for this fork.
"""
import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, help="dataset root; writes <out>/posegrid/room<R>.npz")
p.add_argument("--room-seed", type=int, default=0)
p.add_argument("--spacing", type=float, default=0.5)
p.add_argument("--headings", type=int, default=16)
p.add_argument("--min-clearance", type=float, default=0.3)
p.add_argument("--altitude", type=float, default=1.5)
p.add_argument("--image-size", type=int, default=224)
p.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="cpu")
args = p.parse_args()

from drone_sim.egl import setup_gpu_rendering  # noqa: E402
setup_gpu_rendering()
import numpy as np  # noqa: E402

from drone_sim.env import DroneFPVEnv  # noqa: E402
from drone_sim.room import RoomConfig  # noqa: E402

path = os.path.join(args.out, "posegrid", f"room{args.room_seed:03d}.npz")
if os.path.exists(path):
    print("exists, skipping:", path)
    sys.exit(0)
env = DroneFPVEnv(RoomConfig.dataset_v1(args.room_seed), image_size=args.image_size, backend=args.backend)
room = env.room
hx, hy = room.cfg.size_x / 2, room.cfg.size_y / 2
xs = np.arange(-hx + args.spacing / 2, hx, args.spacing)
ys = np.arange(-hy + args.spacing / 2, hy, args.spacing)
pts = [(x, y) for x in xs for y in ys if room.point_clearance(np.array([x, y, args.altitude])) >= args.min_clearance]
yaws = np.linspace(-math.pi, math.pi, args.headings, endpoint=False).astype(np.float32)
P, H, S = len(pts), len(yaws), args.image_size
print(f"room {args.room_seed}: {P} positions x {H} headings = {P * H} views", flush=True)
rgb = np.zeros((P, H, S, S, 3), np.uint8)
depth = np.zeros((P, H, S, S), np.float16)
t0 = time.time()
for i, (x, y) in enumerate(pts):
    for j, yaw in enumerate(yaws):
        o = env.reset(position=(x, y, args.altitude), yaw=float(yaw))
        rgb[i, j], depth[i, j] = o["rgb"], o["depth"]
    if i % 50 == 0:
        print(f"{i}/{P} positions, {time.time() - t0:.0f} s", flush=True)
meta = {"room": room.cfg.to_dict(), "wall_patterns": room.wall_pattern_names, "env": env.describe(),
        "spacing": args.spacing, "min_clearance": args.min_clearance, "seconds": time.time() - t0}
os.makedirs(os.path.dirname(path), exist_ok=True)
tmp = path + ".tmp.npz"
np.savez_compressed(tmp, rgb=rgb, depth=depth, xy=np.array(pts, np.float32), z=np.float32(args.altitude), yaws=yaws,
                    clearance=np.array([room.point_clearance(np.array([x, y, args.altitude])) for x, y in pts], np.float32),
                    meta=np.array(json.dumps(meta)))
os.replace(tmp, path)
print(f"saved {path} ({os.path.getsize(path) / 1e6:.0f} MB) in {time.time() - t0:.0f} s")
