#!/usr/bin/env python
"""[ARPL-WM] Time one Genesis drone scene with CPU or GPU physics (rendering is on the GPU either way).

Genesis can only be initialized once per process, so run this once per backend, for example from the
notebook with `!python scripts/drone/bench_backend.py --backend cpu`. Prints build time, render time
and time per action step (10 physics steps + controller + render).
New for this fork.
"""
import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
p = argparse.ArgumentParser()
p.add_argument("--backend", choices=["cpu", "gpu"], required=True)
p.add_argument("--steps", type=int, default=50)
p.add_argument("--image-size", type=int, default=224)
args = p.parse_args()

from drone_sim.egl import setup_gpu_rendering  # noqa: E402
setup_gpu_rendering(verbose=False)
import numpy as np  # noqa: E402

from drone_sim.env import DroneFPVEnv  # noqa: E402
from drone_sim.room import RoomConfig  # noqa: E402

t = time.time()
env = DroneFPVEnv(RoomConfig.dataset_v1(0), image_size=args.image_size, backend=args.backend)
build = time.time() - t
env.reset(position=(0.0, 0.0, 1.5))
t = time.time()
for _ in range(20):
    env.render()
render = (time.time() - t) / 20
env.step(np.zeros(4))                       # first step compiles
t = time.time()
for i in range(args.steps):
    env.step(np.array([0.15 * np.sin(i / 7), 0.0, 0.0, 0.3]))
step = (time.time() - t) / args.steps
print(f"backend {args.backend}: build {build:.0f} s | render {1000 * render:.1f} ms/frame | "
      f"step {1000 * step:.0f} ms (incl. render) | 150-step episode ~{150 * step:.0f} s")
