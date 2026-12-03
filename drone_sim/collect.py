"""[ARPL-WM] Fly drone episodes, save them with labels, and pack them for DINO-WM.

Dataset v1 (December 2026). Every episode lasts up to `max_steps` actions (150 = 15 s at 10 Hz) at a
fixed altitude, and is one of three kinds (`mode`):
  planned  A* path to a goal, flown by the path follower with small held action noise. When the goal
           is reached a new goal is drawn and the flight continues (a new "leg").
  detour   Same, but now and then the follower is replaced for 1 to 3 s by smooth random actions;
           afterwards the path is re-planned from wherever the drone ended up (recovery data).
  explore  Smooth random actions only (no goal), allowed to touch obstacles.
A collision does not end the episode at once: `post_collision_steps` more steps are recorded
(0.5 s by default), then it stops, before the drone tumbles.

Leg 0 of planned and detour episodes is drawn so that about half the episodes start with the goal
visible and half with it hidden (labels `goal_visible_start`, `goal_hidden_start`). Visible: clear line
of sight, inside the camera's field of view, and the straight line is wide enough to fly, so the drone
flies straight at the goal. Hidden: a pillar blocks the line of sight, so the path goes around.

Raw format, one file per episode (safe for many parallel jobs): <out>/raw/room<R>_ep<E>.npz
  per frame (T+1):  rgb uint8 (S,S,3) | depth float16 (S,S) meters | state float32 (13)
                    goal float32 (3) current goal, NaN when none | leg int16 | goal_dist float32
                    (straight line) | goal_geodesic float32 (shortest flyable path, NaN when none)
                    goal_los bool | goal_in_fov bool | goal_visible bool (both) | goal_bearing float32
                    (rad, goal direction relative to heading) | clearance float32 (m to nearest surface)
  per action (T):   action float32 (4) executed | expert_action float32 (4) follower action without
                    noise, NaN on random steps | policy uint8 (0 follower, 1 random) | collision bool
                    (geometric or Genesis contact) | genesis_contact bool | rpm float32 (4)
  path_xyz float32 (N,3), path_leg int16 (N): every planned path, including re-plans
  meta json: episode labels (mode, outcome, goal_visible_start, legs, ...), all configs, room boxes,
             camera, timing.
Packed DINO-WM format (`pack_dataset`): same layout as PointMaze plus depths/ and labels/, see there.
Written new for this fork.
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .follower import FollowerConfig, PathFollower, wrap, yaw_from_quat_wxyz
from .planner import GeodesicField, PlannerConfig, _line_free, plan_path

MODES = ("planned", "detour", "explore")


@dataclass
class EpisodeConfig:
    max_steps: int = 150                  # actions per episode (15 s at 10 Hz)
    altitude: float = 1.5                 # fixed flight height, m
    mode_mix: dict = field(default_factory=lambda: {"planned": 0.60, "detour": 0.25, "explore": 0.15})
    visible_fraction: Optional[float] = None  # None: first goal drawn freely (visibility only recorded);
                                              # a number forces that share of first goals to be visible (biases
                                              # starts/goals: only ~3% of free pairs in room 0 are visible)
    random_start_yaw: bool = True         # free (unbalanced) first legs start at a random heading, not facing the path
    speed_range: tuple = (0.6, 1.5)       # cruise speed per episode, m/s
    noise_std: float = 0.1                # follower action noise (forward, left, yaw rate; none on altitude)
    noise_hold: int = 5                   # steps each noise sample is held
    min_leg_distance: float = 3.0         # straight start-goal distance, m
    first_leg_max_steps: int = 120        # leg 0 must be flyable within this many steps at the cruise speed
    post_collision_steps: int = 5         # steps recorded after the first collision
    detour_rate: float = 1 / 50           # chance per follower step to start a random segment (about every 5 s)
    detour_len: tuple = (8, 20)           # random segment length, steps
    safe_random_prob: float = 0.6         # share of random segments / explore episodes with obstacle avoidance on
    avoid_lookahead: float = 0.8          # s: avoidance looks this far ahead along the commanded velocity
    avoid_clearance: float = 0.5          # m: steer away when the look-ahead point is closer than this
    clearance: float = 0.55               # planner distance from obstacles, m (0.45 gave ~25% noise collisions)
    ou_theta: float = 0.15                # smooth random actions: Ornstein-Uhlenbeck pull to the mean
    ou_sigma: float = 0.15                # and step noise
    ou_mean: tuple = (0.3, 0.0, 0.0)      # forward, left, yaw rate (a forward drift, ~0.9 m/s, explores more)
    ou_low: tuple = (-0.3, -0.4, -1.0)
    ou_high: tuple = (0.6, 0.4, 1.0)
    explore_start_clearance: float = 0.6  # random-start distance from obstacles, m
    fov_deg: float = 90.0                 # camera field of view used for the visibility labels

    def to_dict(self) -> dict:
        return asdict(self)


class SmoothRandom:
    """Ornstein-Uhlenbeck random actions for forward, left and yaw rate; altitude is held."""

    def __init__(self, cfg: EpisodeConfig, rng: np.random.Generator, init=None):
        self.cfg, self.rng = cfg, rng
        self.x = np.array(cfg.ou_mean, float) if init is None else np.asarray(init, float).copy()

    def __call__(self) -> np.ndarray:
        c = self.cfg
        self.x = self.x + c.ou_theta * (np.asarray(c.ou_mean) - self.x) + c.ou_sigma * self.rng.normal(size=3)
        self.x = np.clip(self.x, c.ou_low, c.ou_high)
        return self.x.copy()


def avoid(room, state, a: np.ndarray, cfg: EpisodeConfig, gain_xy: float = 2.96) -> np.ndarray:
    """Obstacle avoidance for random actions (uses the true room geometry, which is fine for data
    collection): if the point the drone heads to in `avoid_lookahead` s is too close to something,
    slow down and turn toward the freer side. Collisions can still happen, just less often."""
    pos, yaw = np.asarray(state[:3], float), yaw_from_quat_wxyz(state[3:7])
    c, s_ = math.cos(yaw), math.sin(yaw)
    v = np.array([c * a[0] - s_ * a[1], s_ * a[0] + c * a[1], 0.0]) * gain_xy
    ahead = pos + v * cfg.avoid_lookahead
    if room.point_clearance(ahead) >= cfg.avoid_clearance and room.inside(ahead):
        return a
    probe = lambda ang: room.point_clearance(pos + 1.0 * np.array([math.cos(yaw + ang), math.sin(yaw + ang), 0.0]))
    turn = 1.0 if probe(0.8) > probe(-0.8) else -1.0
    out = np.array(a, np.float32)
    out[0], out[1] = min(out[0], 0.0) * 0.5, out[1] * 0.3     # stop moving forward, damp sideways
    out[3] = turn * 0.9
    return out


def altitude_hold(state, z_ref: float, speed_per_action_z: float = 1.78) -> float:
    return float(np.clip((1.5 * (z_ref - state[2]) - 0.5 * state[9]) / speed_per_action_z, -1, 1))


def _free_cells(room, planner_cfg: PlannerConfig, z: float, clearance: Optional[float] = None):
    key = ("_free_cells", z, clearance or planner_cfg.clearance, planner_cfg.resolution)
    cache = room.__dict__.setdefault("_cache", {})
    if key not in cache:
        g = room.occupancy_grid(planner_cfg.resolution, clearance or planner_cfg.clearance, (z, z))
        cache[key] = np.array([g.to_world(i, j) for i, j in np.argwhere(~g.blocked)])
    return cache[key]


def goal_view(room, pos, yaw: float, goal, fov_deg: float):
    """(line of sight, inside field of view, bearing) for a goal seen from pos with heading yaw."""
    if goal is None or not np.all(np.isfinite(goal)):
        return False, False, float("nan")
    bearing = wrap(math.atan2(goal[1] - pos[1], goal[0] - pos[0]) - yaw)
    los = room.line_of_sight(pos, goal)
    return bool(los), bool(abs(bearing) < math.radians(fov_deg) / 2), float(bearing)


def leg_view(room, planner_cfg: PlannerConfig, a, b, yaw: float, fov_deg: float, z: float) -> dict:
    """Start-of-leg visibility labels. visible: clear line of sight, inside the field of view, and the
    straight line is wide enough to fly (planner clearance), so the planned path is that straight line.
    hidden: a pillar blocks the line of sight. Anything else (seen through a gap too narrow to fly, or
    outside the field of view) is neither and is not used when a visible or hidden goal is requested."""
    los, in_fov, _ = goal_view(room, a, yaw, b, fov_deg)
    grid = room.__dict__.setdefault("_cache", {}).get(("_grid", z, planner_cfg.clearance))
    if grid is None:
        grid = room.occupancy_grid(planner_cfg.resolution, planner_cfg.clearance, (z, z))
        room._cache[("_grid", z, planner_cfg.clearance)] = grid
    straight = bool(_line_free(grid, a[:2], b[:2]))
    return dict(los=los, in_fov=in_fov, straight=straight, visible=bool(los and in_fov and straight), hidden=not los)


def sample_leg(room, planner_cfg: PlannerConfig, cfg: EpisodeConfig, rng: np.random.Generator, start=None,
               start_yaw: Optional[float] = None, want_visible: Optional[bool] = None,
               max_length: Optional[float] = None, tries: int = 3000):
    """Draw a goal (and a start, if not given) with a collision-free path. When want_visible is set,
    keep drawing until the goal visibility from the start matches it (gives up after `tries`).
    Returns dict(start, goal, path, yaw, los, in_fov, visible, matched)."""
    z = cfg.altitude
    cells = _free_cells(room, planner_cfg, z)
    fallback = None
    for _ in range(tries):
        a = np.array([*cells[rng.integers(len(cells))], z]) if start is None else np.asarray(start, float)
        b = np.array([*cells[rng.integers(len(cells))], z])
        if np.linalg.norm(a[:2] - b[:2]) < cfg.min_leg_distance:
            continue
        path = plan_path(room, np.array([a[0], a[1], z]), b, planner_cfg)
        if path is None:
            continue
        length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        if max_length is not None and length > max_length:
            continue
        if start_yaw is None:
            k = min(5, len(path) - 1)
            yaw = math.atan2(path[k, 1] - path[0, 1], path[k, 0] - path[0, 0])
        else:
            yaw = start_yaw
        leg = dict(start=a, goal=b, path=path, yaw=yaw, length=length, matched=True,
                   **leg_view(room, planner_cfg, a, b, yaw, cfg.fov_deg, z))
        if want_visible is None or (leg["visible"] if want_visible else leg["hidden"]):
            return leg
        fallback = fallback or leg
    if fallback is None:
        raise RuntimeError("no valid leg found")
    fallback["matched"] = False
    return fallback


# Split name -> RNG stream id (episode k of a split is reproducible on its own). Test sets, all room 0, planned only:
#   test_visible  first goal visible at the start (drone facing its path)
#   test_hidden   first goal hidden behind a pillar (drone facing its path)
#   test_free     start, heading and goal drawn like in train (no visibility balancing, random heading)
SPLITS = {"train": 0, "test_visible": 1, "eval": 2, "test_hidden": 3, "test_free": 4}


def episode_plan(split: str, k: int):
    """(mode, want_visible) for episode k of a split, fixed by the index so every shard gets the same mix:
    train/eval: per block of 20 episodes 12 planned, 5 detour, 3 explore (60/25/15 %); start and first goal
    drawn freely (want_visible None, visibility only recorded), random start heading.
    test_visible / test_hidden / test_free: planned only, see SPLITS (planning tasks and held-out flights)."""
    if split.startswith("test_"):
        return "planned", {"test_visible": True, "test_hidden": False, "test_free": None}[split]
    slot = k % 20
    mode = "planned" if slot < 12 else "detour" if slot < 17 else "explore"
    return mode, None


def episode_rng(room_seed: int, split: str, k: int) -> np.random.Generator:
    return np.random.default_rng([room_seed, SPLITS[split], k])


def run_episode(env, cfg: EpisodeConfig, rng: np.random.Generator, mode: Optional[str] = None,
                want_visible: Optional[bool] = None, planner_cfg: Optional[PlannerConfig] = None,
                follower_cfg: Optional[FollowerConfig] = None, start=None, goal=None) -> dict:
    """Fly and record one episode. `start`/`goal` (x, y) pin leg 0 of a planned/detour episode."""
    room = env.room
    z = cfg.altitude
    planner_cfg = planner_cfg or PlannerConfig(z_range=(z, z), min_distance=cfg.min_leg_distance, clearance=cfg.clearance)
    mode = mode or str(rng.choice(list(cfg.mode_mix), p=np.array(list(cfg.mode_mix.values())) / sum(cfg.mode_mix.values())))
    assert mode in MODES, mode
    if mode != "explore" and want_visible is None and start is None and cfg.visible_fraction is not None:
        want_visible = bool(rng.random() < cfg.visible_fraction)
    speed = float(rng.uniform(*cfg.speed_range))
    dt_action = env.dt * env.substeps
    fcfg = follower_cfg or FollowerConfig()
    fcfg = FollowerConfig(**{**fcfg.to_dict(), "cruise_speed": speed, "action_noise_std": cfg.noise_std,
                             "noise_hold": cfg.noise_hold, "noise_dims": (1.0, 1.0, 0.0, 1.0),
                             "altitude_gain": 1.5, "yaw_rate_scale": env.yaw_rate_scale})

    # ---- leg 0 / start
    legs, paths = [], []
    if mode == "explore":
        cells = _free_cells(room, planner_cfg, z, cfg.explore_start_clearance)
        p0 = np.array([*cells[rng.integers(len(cells))], z])
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        leg = None
    else:
        if start is not None and goal is not None:
            a, b = np.array([start[0], start[1], z]), np.array([goal[0], goal[1], z])
            path = plan_path(room, a, b, planner_cfg)
            if path is None:
                raise ValueError(f"no collision-free path from {a} to {b}")
            k = min(5, len(path) - 1)
            yaw = math.atan2(path[k, 1] - path[0, 1], path[k, 0] - path[0, 0])
            leg = dict(start=a, goal=b, path=path, yaw=yaw, matched=True,
                       length=float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))),
                       **leg_view(room, planner_cfg, a, b, yaw, cfg.fov_deg, z))
        else:
            # Balanced (test) legs start facing the path, so "visible" means "in view at the start".
            # Free (train) legs start at a random heading when cfg.random_start_yaw.
            yaw_free = float(rng.uniform(-math.pi, math.pi)) if (want_visible is None and cfg.random_start_yaw) else None
            leg = sample_leg(room, planner_cfg, cfg, rng, start_yaw=yaw_free, want_visible=want_visible,
                             max_length=speed * dt_action * cfg.first_leg_max_steps)
        p0, yaw0 = leg["start"], leg["yaw"]

    follower = field_ = None

    def start_leg(leg, step):
        nonlocal follower, field_
        follower = PathFollower(leg["path"], fcfg, rng)
        field_ = GeodesicField(room, leg["goal"], planner_cfg, z)
        paths.append((leg["path"], len(legs)))
        legs.append({"leg": len(legs), "start_step": step, "start": leg["start"].tolist(), "goal": leg["goal"].tolist(),
                     "path_length_m": leg["length"], "straight_m": float(np.linalg.norm(leg["goal"] - leg["start"])),
                     "goal_los_start": leg["los"], "goal_in_fov_start": leg["in_fov"],
                     "goal_straight_start": leg["straight"], "goal_visible_start": leg["visible"],
                     "goal_hidden_start": leg["hidden"], "visibility_matched": leg["matched"],
                     "reached_step": None, "replans": 0})

    if leg is not None:
        start_leg(leg, 0)

    t0 = time.time()
    obs = env.reset(position=p0, yaw=yaw0)
    F = {k: [] for k in ("rgb", "depth", "state", "goal", "leg", "goal_dist", "goal_geodesic", "goal_los",
                         "goal_in_fov", "goal_visible", "goal_bearing", "clearance")}
    A = {k: [] for k in ("action", "expert_action", "policy", "collision", "genesis_contact", "rpm")}

    def log_frame(obs):
        s = obs["state"]
        pos, yaw = s[:3], yaw_from_quat_wxyz(s[3:7])
        g = np.array(legs[-1]["goal"]) if legs and follower is not None else np.full(3, np.nan)
        los, in_fov, bearing = goal_view(room, pos, yaw, g, cfg.fov_deg)
        F["rgb"].append(obs["rgb"]); F["depth"].append(obs["depth"]); F["state"].append(s)
        F["goal"].append(g); F["leg"].append(len(legs) - 1 if follower is not None else -1)
        F["goal_dist"].append(float(np.linalg.norm(g - pos)) if follower is not None else np.nan)
        F["goal_geodesic"].append(field_(pos) if field_ is not None else np.nan)
        F["goal_los"].append(los); F["goal_in_fov"].append(in_fov); F["goal_visible"].append(los and in_fov)
        F["goal_bearing"].append(bearing); F["clearance"].append(room.point_clearance(pos))

    log_frame(obs)
    random_left, ou, hover = 0, None, False
    safe = False
    explore_safe = None
    if mode == "explore":
        ou = SmoothRandom(cfg, rng)
        safe = explore_safe = bool(rng.random() < cfg.safe_random_prob)
    outcome, first_collision, stop_at, stop_reason = None, None, None, None
    n_random, n_segments = 0, 0
    for t in range(cfg.max_steps):
        s = obs["state"]
        if hover:
            a = np.array([0.0, 0.0, altitude_hold(s, z), 0.0], np.float32)
            expert, policy = a.copy(), 0
        elif mode == "explore" or random_left > 0 or follower is None:
            r = ou()
            a = np.array([r[0], r[1], altitude_hold(s, z), r[2]], np.float32)
            if safe:
                a = avoid(room, s, a, cfg)              # changes only the executed action, not the random process
            expert, policy = np.full(4, np.nan, np.float32), 1
            n_random += 1
            if random_left > 0:
                random_left -= 1
                if random_left == 0:            # back to the follower: re-plan from here
                    new = plan_path(room, np.array([s[0], s[1], z]), np.array(legs[-1]["goal"]), planner_cfg)
                    if new is None:
                        new = plan_path(room, np.array([s[0], s[1], z]), np.array(legs[-1]["goal"]),
                                        PlannerConfig(**{**planner_cfg.to_dict(), "clearance": 0.3}))
                    if new is None:
                        random_left = 5         # still too close to something: a little more random flight
                    else:
                        follower = PathFollower(new, fcfg, rng)
                        paths.append((new, len(legs) - 1))
                        legs[-1]["replans"] += 1
        else:
            a = follower(s)
            expert, policy = follower.last_clean.copy(), 0
            if mode == "detour" and rng.random() < cfg.detour_rate:
                random_left = int(rng.integers(cfg.detour_len[0], cfg.detour_len[1] + 1))
                ou = SmoothRandom(cfg, rng, init=[a[0], a[1], a[3]])
                safe = bool(rng.random() < cfg.safe_random_prob)
                n_segments += 1

        obs, info = env.step(a)
        A["action"].append(np.asarray(a, np.float32)); A["expert_action"].append(expert); A["policy"].append(policy)
        A["collision"].append(info["collision"]); A["genesis_contact"].append(info["genesis_contact"])
        A["rpm"].append(np.asarray(info["rpm"], np.float32))

        pos = obs["state"][:3]
        if follower is not None and random_left == 0 and policy == 0 and follower.reached(pos):
            legs[-1]["reached_step"] = t + 1
            try:
                nxt = sample_leg(room, planner_cfg, cfg, rng, start=np.array([pos[0], pos[1], z]),
                                 start_yaw=yaw_from_quat_wxyz(obs["state"][3:7]), tries=1000)
                nxt["start"] = np.array([pos[0], pos[1], z])
                start_leg(nxt, t + 1)
            except RuntimeError:
                follower = field_ = None    # nowhere to go (rare): hover in place
                hover = True
        log_frame(obs)

        if (info["collision"] or info["crashed"]) and first_collision is None:
            first_collision = t
            stop_at = t + cfg.post_collision_steps
            stop_reason = "crashed" if info["crashed"] and not info["collision"] else "collision"
        if not room.inside(pos) or pos[2] < 0.15:
            stop_reason = "crashed"
            break
        if stop_at is not None and t >= stop_at:
            break

    if stop_reason is not None:
        outcome = stop_reason
    elif mode == "explore":
        outcome = "complete"
    else:
        outcome = "success" if legs[0]["reached_step"] is not None else "timeout"

    elapsed = time.time() - t0
    frames = {k: np.asarray(v) for k, v in F.items()}
    acts = {k: np.asarray(v) for k, v in A.items()}
    T = len(acts["action"])
    final = frames["state"][-1][:3]
    leg0 = legs[0] if legs else {}
    meta = {
        "mode": mode, "outcome": outcome, "steps": T,
        "any_collision": bool(acts["collision"].any()), "first_collision_step": first_collision,
        "goal_visible_start": leg0.get("goal_visible_start"), "goal_los_start": leg0.get("goal_los_start"),
        "goal_in_fov_start": leg0.get("goal_in_fov_start"), "goal_straight_start": leg0.get("goal_straight_start"),
        "goal_hidden_start": leg0.get("goal_hidden_start"), "visibility_requested": want_visible,
        "visibility_matched": leg0.get("visibility_matched"),
        "leg0_reached": leg0.get("reached_step") is not None, "leg0_reached_step": leg0.get("reached_step"),
        "legs_reached": sum(l["reached_step"] is not None for l in legs), "n_legs": len(legs), "legs": legs,
        "start": frames["state"][0][:3].tolist(), "start_yaw": yaw0, "final_position": final.tolist(),
        "hindsight_goal": final.tolist(),
        "cruise_speed": speed, "noise_std": cfg.noise_std, "random_steps": n_random,
        "random_segments": n_segments, "explore_avoidance": explore_safe,
        "random_fraction": n_random / max(T, 1), "min_clearance_m": float(np.min(frames["clearance"])),
        "seconds": elapsed, "steps_per_second": T / max(elapsed, 1e-9),
        "room": room.cfg.to_dict(), "wall_patterns": getattr(room, "wall_pattern_names", []),
        "room_boxes": [{"kind": b.kind, "center": list(b.center), "size": list(b.size), "color": list(b.color)}
                       for b in room.boxes],
        "planner": planner_cfg.to_dict(), "follower": fcfg.to_dict(), "episode": cfg.to_dict(),
        "env": env.describe() if hasattr(env, "describe") else {},
    }
    path_xyz = np.concatenate([p for p, _ in paths]).astype(np.float32) if paths else np.zeros((0, 3), np.float32)
    path_leg = np.concatenate([np.full(len(p), l, np.int16) for p, l in paths]) if paths else np.zeros(0, np.int16)
    return {
        "rgb": frames["rgb"].astype(np.uint8), "depth": frames["depth"].astype(np.float16),
        "state": frames["state"].astype(np.float32), "goal": frames["goal"].astype(np.float32),
        "leg": frames["leg"].astype(np.int16), "goal_dist": frames["goal_dist"].astype(np.float32),
        "goal_geodesic": frames["goal_geodesic"].astype(np.float32), "goal_los": frames["goal_los"].astype(bool),
        "goal_in_fov": frames["goal_in_fov"].astype(bool), "goal_visible": frames["goal_visible"].astype(bool),
        "goal_bearing": frames["goal_bearing"].astype(np.float32), "clearance": frames["clearance"].astype(np.float32),
        "action": acts["action"].reshape(T, 4).astype(np.float32),
        "expert_action": acts["expert_action"].reshape(T, 4).astype(np.float32),
        "policy": acts["policy"].astype(np.uint8), "collision": acts["collision"].astype(bool),
        "genesis_contact": acts["genesis_contact"].astype(bool), "rpm": acts["rpm"].reshape(T, -1).astype(np.float32),
        "path_xyz": path_xyz, "path_leg": path_leg, "meta": meta,
    }


def save_episode(ep: dict, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    arrays = {k: v for k, v in ep.items() if k != "meta"}
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(ep["meta"])), **arrays)
    os.replace(tmp, path)       # never leave a half-written episode behind if a job is killed
    return path


def load_episode(path: str, frames: bool = True) -> dict:
    """frames=False skips rgb and depth (fast, for statistics)."""
    with np.load(path, allow_pickle=False) as f:
        ep = {k: f[k] for k in f.files if k != "meta" and (frames or k not in ("rgb", "depth"))}
        ep["meta"] = json.loads(str(f["meta"]))
    return ep


EPISODE_LABELS = ("mode", "outcome", "steps", "any_collision", "first_collision_step", "goal_visible_start",
                  "goal_hidden_start", "goal_straight_start", "goal_los_start", "goal_in_fov_start", "leg0_reached", "leg0_reached_step", "legs_reached",
                  "n_legs", "start", "start_yaw", "final_position", "cruise_speed", "noise_std",
                  "random_fraction", "random_segments", "explore_avoidance", "min_clearance_m", "legs", "wall_patterns")
STEP_LABELS = ("goal", "leg", "goal_dist", "goal_geodesic", "goal_los", "goal_in_fov", "goal_visible",
               "goal_bearing", "clearance", "expert_action", "policy", "collision", "genesis_contact")


def pack_dataset(raw, out_dir: str, only_success: bool = False, min_steps: int = 2, modes=None) -> dict:
    """Convert raw episodes into the DINO-WM layout:
        states.pth (N, T_max, 13), actions.pth (N, T_max, 4) zero padded, seq_lengths.pth (N,) frames
        obses/episode_XXX.pth uint8 (T+1, S, S, 3) | depths/episode_XXX.pth float16 (T+1, S, S) meters
        labels/episode_XXX.pth dict of per-step labels (see STEP_LABELS) as tensors
        episodes.json per-episode labels | dataset_info.json counts and settings
    `raw` is a glob pattern or a list of files. `modes` keeps only those episode modes."""
    import torch

    files = sorted(glob.glob(raw)) if isinstance(raw, str) else sorted(raw)
    if not files:
        raise FileNotFoundError(raw)
    for sub in ("obses", "depths", "labels"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    states, actions, lengths, metas, skipped = [], [], [], [], 0
    first_meta = None
    for f in files:
        ep = load_episode(f)
        m0 = ep["meta"]
        if (only_success and m0["outcome"] != "success") or len(ep["action"]) < min_steps \
                or (modes is not None and m0.get("mode") not in modes):
            skipped += 1
            continue
        first_meta = first_meta or m0
        i = len(lengths)
        act = np.concatenate([ep["action"], np.zeros((1, 4), np.float32)])   # pad: one action per frame
        torch.save(torch.from_numpy(ep["rgb"]), os.path.join(out_dir, "obses", f"episode_{i:03d}.pth"))
        torch.save(torch.from_numpy(ep["depth"]), os.path.join(out_dir, "depths", f"episode_{i:03d}.pth"))
        torch.save({k: torch.from_numpy(np.asarray(ep[k])) for k in STEP_LABELS if k in ep},
                   os.path.join(out_dir, "labels", f"episode_{i:03d}.pth"))
        states.append(ep["state"]); actions.append(act); lengths.append(len(ep["state"]))
        m = {k: m0.get(k) for k in EPISODE_LABELS}
        m.update(source_file=os.path.basename(f), index=i, room_seed=m0["room"]["seed"])
        metas.append(m)
    T = max(lengths)
    S = np.zeros((len(lengths), T, 13), np.float32)
    A = np.zeros((len(lengths), T, 4), np.float32)
    for i, (s, a) in enumerate(zip(states, actions)):
        S[i, :len(s)] = s; A[i, :len(a)] = a
    torch.save(torch.from_numpy(S), os.path.join(out_dir, "states.pth"))
    torch.save(torch.from_numpy(A), os.path.join(out_dir, "actions.pth"))
    torch.save(torch.tensor(lengths, dtype=torch.long), os.path.join(out_dir, "seq_lengths.pth"))
    with open(os.path.join(out_dir, "episodes.json"), "w") as f:
        json.dump(metas, f, indent=1)

    def count(key, values):
        return {str(v): sum(m.get(key) == v for m in metas) for v in values}

    info = {
        "n_episodes": len(lengths), "skipped": skipped, "max_len": T, "total_frames": int(sum(lengths)),
        "modes": count("mode", MODES),
        "outcomes": count("outcome", ("success", "timeout", "complete", "collision", "crashed")),
        "goal_visible_start": count("goal_visible_start", (True, False, None)),
        "rooms": sorted({m["room_seed"] for m in metas}),
        "state_layout": "pos(3) quat_wxyz(4) lin_vel(3) ang_vel(3), world frame",
        "action_layout": "forward, left, up, yaw_rate in [-1,1], heading frame; action[t]: frame t -> t+1",
        "depth_units": "meters, float16", "image_size": first_meta["env"].get("image_size"),
        "env": first_meta["env"], "episode_config": first_meta["episode"],
        "packed_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
    }
    with open(os.path.join(out_dir, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info
