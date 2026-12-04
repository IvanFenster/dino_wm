#!/usr/bin/env python
"""[ARPL-WM] Check the episode code without Genesis or a GPU (runs on a login node in about a minute).

A kinematic stand-in for DroneFPVEnv moves the drone exactly as the action asks (the action is a
velocity command: 2.96 m/s per unit horizontally, 1.78 m/s vertically) and renders blank images.
It checks all three modes, leg chaining, detours and re-planning, collision cut-off, the varied margin,
smooth random actions, plan_* tasks with goal views, labels and packing with a mix. It does not check flight quality: the notebook does that with the real drone.
    python scripts/drone/test_episode_logic.py --episodes 40
New for this fork.
"""
import argparse
import math
import os
import sys
import tempfile
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from drone_sim.collect import EpisodeConfig, episode_plan, episode_rng, load_episode, pack_dataset, run_episode, save_episode  # noqa: E402
from drone_sim.room import Room, RoomConfig  # noqa: E402


class KinematicEnv:
    def __init__(self, room, image_size=16):
        self.room, self.image_size = room, image_size
        self.dt, self.substeps, self.yaw_rate_scale = 0.01, 10, 1.0

    def describe(self):
        return {"image_size": self.image_size, "kinematic_test_env": True}

    def _obs(self):
        c, s = math.cos(self.yaw / 2), math.sin(self.yaw / 2)
        state = np.r_[self.p, c, 0, 0, s, self.v, 0, 0, 0].astype(np.float32)
        S = self.image_size
        return {"rgb": np.zeros((S, S, 3), np.uint8), "depth": np.zeros((S, S), np.float32), "state": state}

    def reset(self, position, yaw=0.0):
        self.p, self.yaw, self.v = np.array(position, float), float(yaw), np.zeros(3)
        return self._obs()

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.v = np.array([(c * a[0] - s * a[1]) * 2.96, (s * a[0] + c * a[1]) * 2.96, a[2] * 1.78])
        self.p = self.p + self.v * 0.1
        self.yaw += a[3] * 0.1
        clearance = self.room.point_clearance(self.p)
        collision = clearance < 0.2
        return self._obs(), {"crashed": False, "collision": bool(collision), "genesis_contact": False,
                             "clearance": clearance, "rpm": np.zeros(4)}


p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=40)
p.add_argument("--room-seed", type=int, default=0)
args = p.parse_args()

env = KinematicEnv(Room(RoomConfig.dataset_v1(args.room_seed)))
cfg = EpisodeConfig()
tmp = tempfile.mkdtemp()
modes, outcomes, vis, lens, legs = Counter(), Counter(), Counter(), [], []
n3 = args.episodes // 3
jobs = [("train", k) for k in list(range(n3)) + list(range(1000, 1000 + n3)) + list(range(2000, 2000 + args.episodes - 2 * n3))]
jobs += [(sp, k) for sp in ("plan_visible", "plan_hidden", "plan_free") for k in range(3)]
margins, side, acts = [], Counter(), {True: [], False: []}
for k, (split, kk) in enumerate(jobs):
    mode, want_visible = episode_plan(split, kk)
    run_cfg = EpisodeConfig(goal_views=8) if split.startswith("plan_") else cfg
    ep = run_episode(env, run_cfg, episode_rng(args.room_seed, split, kk), mode=mode, want_visible=want_visible)
    m = ep["meta"]
    T = m["steps"]
    assert ep["rgb"].shape[0] == T + 1 and ep["action"].shape == (T, 4) and ep["goal"].shape == (T + 1, 3)
    assert np.all(np.isnan(ep["expert_action"][ep["policy"] == 1]))
    assert abs(ep["state"][:, 2] - cfg.altitude).max() < 0.3, "altitude drifted"
    if split.startswith("plan_"):
        assert ep["goal_views_rgb"].shape[0] == 8 and ep["goal_views_yaw"].shape == (8,)
        if want_visible is not None:
            assert m["goal_visible_start"] == want_visible, (split, m["goal_visible_start"])
    else:
        assert "goal_views_rgb" not in ep
        margins.append(m["clearance"])
        assert cfg.clearance_range[0] <= m["clearance"] <= cfg.clearance_range[1]
    if not split.startswith("plan_") and mode != "explore":
        side[m["sideways"]] += 1
        acts[m["sideways"]].append(ep["action"][ep["policy"] == 0])
    rnd = ep["policy"] == 1
    if rnd.sum() > 2 and mode == "explore":
        da = np.abs(np.diff(ep["action"][:, [0, 1, 3]], axis=0)).max()
        assert da <= cfg.random_max_delta + 1e-5, f"random action jumped by {da:.3f}"
    if m["any_collision"]:
        assert T <= m["first_collision_step"] + cfg.post_collision_steps + 1
    modes[m["mode"]] += 1; outcomes[(m["mode"], m["outcome"])] += 1
    vis[m["goal_visible_start"]] += 1; lens.append(T); legs.append(m["legs_reached"])
    save_episode(ep, os.path.join(tmp, "raw", f"room000_ep{k:05d}.npz"))
    if k == 0:
        back = load_episode(os.path.join(tmp, "raw", "room000_ep00000.npz"))
        assert back["meta"]["mode"] == m["mode"] and back["goal_geodesic"].shape == (T + 1,)

print(f"margin per flight: {min(margins):.2f}-{max(margins):.2f} m")
print("planned/detour flights sideways:", dict(side))
for k_, a_ in acts.items():
    if a_:
        a_ = np.concatenate(a_)
        print(f"  sideways={k_}: follower steps |left|>0.3: {100 * (np.abs(a_[:, 1]) > 0.3).mean():.1f}%, >0.5: {100 * (np.abs(a_[:, 1]) > 0.5).mean():.1f}%, forward<-0.3: {100 * (a_[:, 0] < -0.3).mean():.1f}%, forward>0.5: {100 * (a_[:, 0] > 0.5).mean():.1f}%")
print("modes", dict(modes))
print("outcomes", dict(outcomes))
print("goal visible at start (planned/detour; None = explore)", dict(vis))
print(f"steps: mean {np.mean(lens):.0f}, min {min(lens)}, max {max(lens)} | goals reached per episode: mean {np.mean(legs):.1f}")
mix = {"planned": 3, "detour": 2, "explore": 1}
info = pack_dataset(os.path.join(tmp, "raw", "*.npz"), os.path.join(tmp, "packed"), mix=mix)
assert info["modes"] == {k: str(v) and v for k, v in mix.items()}, info["modes"]
print("packed", info["n_episodes"], "episodes,", info["total_frames"], "frames ->", os.path.join(tmp, "packed"))
print("OK")
