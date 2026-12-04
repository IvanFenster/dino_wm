"""[ARPL-WM] Room layout for the Genesis drone environment, independent of Genesis.

A room is a rectangle with four walls plus box obstacles ("pillars"), all axis-aligned.
Keeping the layout as plain numbers (not Genesis entities) lets the planner, the collision
check and the plots use the exact same geometry the simulator builds.

Default values reproduce the Colab arena (`DroneFPVEnv._add_arena` in the "Drone environment"
notebook): 12 x 12 m, 3 m walls, 14 pillars, the same random draws in the same order, so
`RoomConfig(seed=0)` gives the same pillars as `DroneFPVEnv(seed=0)` in Colab.

To grow the room, change `size_x` / `size_y` / `num_pillars`, or add your own boxes
(interior walls, doorways) through `extra_boxes`.

Dataset v1 (`RoomConfig.dataset_v1(seed)`, December 2026) changes three things, all switched off by
default so older configs still give the same room:
  - denser pillars (30), all taller than the flight altitude, with rectangular footprints and a
    minimum gap between pillars,
  - each outer wall gets its own relief pattern (vertical stripes, horizontal bands, checkerboard,
    dots or diagonal steps) in a second color, sticking 5 cm out of the wall. So the four walls
    differ in shape, not only in color, and the pattern also shows in depth.
  - a fixed flight altitude (`flight_z`) used by the planner and the episode code.
The patterns are "decor": drawn by the renderer as one mesh, ignored by the physics (they sit
inside the wall's clearance margin anyway), but included in the geometric checks.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

WALL_COLORS = [(0.85, 0.35, 0.25), (0.25, 0.55, 0.85), (0.35, 0.75, 0.40), (0.90, 0.75, 0.25)]


@dataclass
class Box:
    """Axis-aligned box: center (x, y, z) and full size (sx, sy, sz), in meters."""
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]
    color: Tuple[float, float, float] = (0.6, 0.6, 0.6)
    kind: str = "pillar"            # "wall", "pillar" or "extra"

    @property
    def lo(self) -> np.ndarray:
        return np.asarray(self.center) - np.asarray(self.size) / 2

    @property
    def hi(self) -> np.ndarray:
        return np.asarray(self.center) + np.asarray(self.size) / 2


@dataclass
class RoomConfig:
    size_x: float = 12.0              # inner extent along x, wall center to wall center (Colab: 2 * 6)
    size_y: float = 12.0
    wall_height: float = 3.0
    wall_thickness: float = 0.2
    num_pillars: int = 14
    pillar_width: Tuple[float, float] = (0.3, 0.8)    # square footprint, uniform range
    pillar_height: Tuple[float, float] = (0.6, 2.8)
    pillar_margin: float = 0.8        # pillar centers stay this far from the walls
    spawn_clear_radius: float = 1.5   # no pillar center within this radius of (0, 0)
    extra_boxes: List[Box] = field(default_factory=list)
    seed: int = 0
    # Dataset v1 options (defaults keep the Colab room unchanged)
    pillar_shape: str = "square"      # "square" (Colab draw order) or "rect" (independent x and y widths)
    pillar_min_gap: float = 0.0       # minimum free gap between pillar footprints, m
    wall_patterns: bool = False       # relief pattern on each outer wall
    pattern_depth: float = 0.05       # how far the pattern sticks out of the wall, m
    flight_z: Optional[float] = None  # fixed flight altitude, m (None: planner draws heights)

    @classmethod
    def dataset_v1(cls, seed: int = 0, **overrides) -> "RoomConfig":
        """The room used for drone dataset v1: 12 x 12 m, 24 pillars, patterned walls, flight at 1.5 m.
        (30 pillars left only about a third of the room flyable at the planner margin; 24 keeps enough
        landmarks and occluders.)"""
        cfg = dict(size_x=12.0, size_y=12.0, wall_height=3.0, num_pillars=24, pillar_width=(0.3, 0.9),
                   pillar_height=(2.0, 3.0), pillar_margin=0.6, spawn_clear_radius=0.0, pillar_shape="rect",
                   pillar_min_gap=0.3, wall_patterns=True, flight_z=1.5, seed=seed)
        cfg.update(overrides)
        return cls(**cfg)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RoomConfig":
        d = dict(d)
        d["extra_boxes"] = [Box(**b) if isinstance(b, dict) else b for b in d.get("extra_boxes", [])]
        for k in ("pillar_width", "pillar_height"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


class Room:
    """Concrete layout drawn from a RoomConfig. `boxes` is everything the simulator builds."""

    def __init__(self, cfg: RoomConfig):
        self.cfg = cfg
        self.half_x = cfg.size_x / 2
        self.half_y = cfg.size_y / 2
        self.decor: List[Box] = self._wall_patterns() if cfg.wall_patterns else []
        self.boxes: List[Box] = self._walls() + self._pillars() + list(cfg.extra_boxes)
        self.wall_pattern_names: List[str] = getattr(self, "_pattern_names", [])

    # Same geometry and colors as the Colab arena.
    def _walls(self) -> List[Box]:
        hx, hy, h, t = self.half_x, self.half_y, self.cfg.wall_height, self.cfg.wall_thickness
        specs = [((hx, 0, h / 2), (t, 2 * hy, h)), ((-hx, 0, h / 2), (t, 2 * hy, h)),
                 ((0, hy, h / 2), (2 * hx, t, h)), ((0, -hy, h / 2), (2 * hx, t, h))]
        return [Box(tuple(map(float, p)), tuple(map(float, s)), c, "wall") for (p, s), c in zip(specs, WALL_COLORS)]

    def _pillars(self) -> List[Box]:
        if self.cfg.pillar_shape != "square" or self.cfg.pillar_min_gap > 0:
            return self._pillars_v1()
        # Draw order matches the Colab code: (x, y), then width, height, color. Do not reorder.
        cfg, rng = self.cfg, np.random.default_rng(self.cfg.seed)
        m = cfg.pillar_margin
        lo = np.array([-self.half_x + m, -self.half_y + m])
        hi = np.array([self.half_x - m, self.half_y - m])
        pillars = []
        while len(pillars) < cfg.num_pillars:
            x, y = rng.uniform(lo, hi, size=2)
            if math.hypot(x, y) < cfg.spawn_clear_radius:
                continue
            width = float(rng.uniform(*cfg.pillar_width))
            height = float(rng.uniform(*cfg.pillar_height))
            color = tuple(float(c) for c in rng.uniform(0.15, 0.95, size=3))
            pillars.append(Box((float(x), float(y), height / 2), (width, width, height), color, "pillar"))
        return pillars

    def _pillars_v1(self) -> List[Box]:
        """Redraw (next random stream) until the free space at flight height is one connected region,
        so any free start can reach any free goal."""
        for attempt in range(200):
            pillars = self._draw_pillars_v1(np.random.default_rng([self.cfg.seed, 1000 + attempt]))
            self.pillar_attempt = attempt
            z = self.cfg.flight_z if self.cfg.flight_z is not None else 1.5
            if _largest_component_fraction(self._grid_for(pillars, 0.1, 0.55, z)) > 0.98:   # 0.55 = v1 planner clearance
                return pillars
        raise RuntimeError("could not draw a connected room; lower num_pillars")

    def _grid_for(self, pillars, res, clearance, z):
        self.boxes = self._walls() + pillars + list(self.cfg.extra_boxes)
        return self.occupancy_grid(res, clearance, (z, z))

    def _draw_pillars_v1(self, rng) -> List[Box]:
        cfg = self.cfg
        m, gap = cfg.pillar_margin, cfg.pillar_min_gap
        pillars: List[Box] = []
        tries = 0
        while len(pillars) < cfg.num_pillars:
            tries += 1
            if tries > 200000:
                raise RuntimeError("could not place all pillars; lower num_pillars or pillar_min_gap")
            wx = float(rng.uniform(*cfg.pillar_width))
            wy = wx if cfg.pillar_shape == "square" else float(rng.uniform(*cfg.pillar_width))
            x = float(rng.uniform(-self.half_x + m + wx / 2, self.half_x - m - wx / 2))
            y = float(rng.uniform(-self.half_y + m + wy / 2, self.half_y - m - wy / 2))
            if math.hypot(x, y) < cfg.spawn_clear_radius:
                continue
            if any(abs(x - p.center[0]) < (wx + p.size[0]) / 2 + gap and abs(y - p.center[1]) < (wy + p.size[1]) / 2 + gap
                   for p in pillars):
                continue
            height = float(rng.uniform(*cfg.pillar_height))
            color = tuple(float(c) for c in rng.uniform(0.15, 0.95, size=3))
            pillars.append(Box((x, y, height / 2), (wx, wy, height), color, "pillar"))
        return pillars

    PATTERNS = ("vstripes", "hstripes", "checker", "dots", "diagonal")

    def _wall_patterns(self) -> List[Box]:
        """Relief tiles on the inner face of each wall. Every wall gets a different pattern type."""
        cfg = self.cfg
        rng = np.random.default_rng([cfg.seed, 7])        # separate stream: pillars do not change
        names = [str(n) for n in rng.permutation(self.PATTERNS)[:4]]
        self._pattern_names = names
        hx, hy, H, t, d = self.half_x, self.half_y, cfg.wall_height, cfg.wall_thickness, cfg.pattern_depth
        # (axis along the wall, its length, fixed coordinate of the inner face, inward normal sign)
        walls = [("y", 2 * hy, hx - t / 2, -1), ("y", 2 * hy, -hx + t / 2, +1),
                 ("x", 2 * hx, hy - t / 2, -1), ("x", 2 * hx, -hy + t / 2, +1)]
        out: List[Box] = []
        for w, ((axis, L, face, sign), name) in enumerate(zip(walls, names)):
            base = np.asarray(WALL_COLORS[w])
            color = tuple(float(c) for c in np.clip(1.0 - base * 0.8 + rng.uniform(-0.1, 0.1, 3), 0.05, 0.95))
            tiles = []                       # (u center, z center, u size, z size) on the wall plane
            z0, z1 = 0.1, H - 0.1
            if name == "vstripes":
                p = float(rng.uniform(0.8, 1.4))
                for u in np.arange(-L / 2 + p / 2, L / 2, p):
                    tiles.append((u, (z0 + z1) / 2, p / 2, z1 - z0))
            elif name == "hstripes":
                p = float(rng.uniform(0.5, 0.8))
                for z in np.arange(z0 + p / 4, z1 - p / 4, p):
                    tiles.append((0.0, z + p / 4, L - 0.3, p / 2))
            elif name == "checker":
                s_ = float(rng.uniform(0.6, 1.0))
                for i, u in enumerate(np.arange(-L / 2 + s_ / 2, L / 2 - s_ / 2 + 1e-6, s_)):
                    for j, z in enumerate(np.arange(z0 + s_ / 2, z1 - s_ / 2 + 1e-6, s_)):
                        if (i + j) % 2 == 0:
                            tiles.append((u, z, s_, s_))
            elif name == "dots":
                p, s_ = float(rng.uniform(0.8, 1.1)), 0.3
                for i, u in enumerate(np.arange(-L / 2 + p / 2, L / 2, p)):
                    for z in np.arange(z0 + p / 2, z1, p):
                        tiles.append((u + (p / 2 if int(round((z - z0) / p)) % 2 else 0.0), z, s_, s_))
            else:  # diagonal: stepped stripes, 45 degrees
                s_ = 0.3
                period = float(rng.uniform(1.5, 2.2))
                n_up = int((z1 - z0) / s_)
                for start in np.arange(-L / 2 - (z1 - z0), L / 2, period):
                    for k in range(n_up):
                        u = start + k * s_ + s_ / 2
                        if -L / 2 + s_ / 2 <= u <= L / 2 - s_ / 2:
                            tiles.append((u, z0 + k * s_ + s_ / 2, s_, s_))
            for u, z, su, sz in tiles:
                if abs(u) + su / 2 > L / 2 - 0.05:
                    continue
                n = face + sign * d / 2
                if axis == "y":
                    out.append(Box((float(n), float(u), float(z)), (d, float(su), float(sz)), color, "decor"))
                else:
                    out.append(Box((float(u), float(n), float(z)), (float(su), d, float(sz)), color, "decor"))
        return out

    def decor_mesh(self, path: str) -> Optional[str]:
        """Write all decor boxes as one vertex-colored mesh (.glb; Genesis reads obj, stl, dae, glb, gltf). Returns the path, or None if no decor."""
        if not self.decor:
            return None
        import trimesh
        parts = []
        for b in self.decor:
            m = trimesh.creation.box(extents=b.size)
            m.apply_translation(b.center)
            m.visual.vertex_colors = np.tile((np.array(list(b.color) + [1.0]) * 255).astype(np.uint8), (len(m.vertices), 1))
            parts.append(m)
        mesh = trimesh.util.concatenate(parts)
        mesh.export(path)
        return path

    # ------------------------------------------------------------------ geometry
    def line_of_sight(self, a: Sequence[float], b: Sequence[float]) -> bool:
        """True when the straight segment a -> b (3D) crosses no pillar or extra box (walls are not checked:
        both points are inside the room)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        dvec = b - a
        for box in self.boxes:
            if box.kind == "wall":
                continue
            lo, hi = box.lo, box.hi
            t0, t1 = 0.0, 1.0
            hit = True
            for k in range(3):
                if abs(dvec[k]) < 1e-12:
                    if a[k] < lo[k] or a[k] > hi[k]:
                        hit = False
                        break
                else:
                    u0, u1 = (lo[k] - a[k]) / dvec[k], (hi[k] - a[k]) / dvec[k]
                    t0, t1 = max(t0, min(u0, u1)), min(t1, max(u0, u1))
                    if t0 > t1:
                        hit = False
                        break
            if hit:
                return False
        return True

    def point_clearance(self, p: Sequence[float]) -> float:
        """Distance from a 3D point to the nearest box surface (negative inside a box) or the floor."""
        p = np.asarray(p, dtype=np.float64)
        best = p[2]                                    # floor at z = 0
        for b in self.boxes + self.decor:
            d = np.maximum(b.lo - p, 0) + np.maximum(p - b.hi, 0)
            outside = float(np.linalg.norm(d))
            if outside > 0:
                best = min(best, outside)
            else:
                best = min(best, -float(np.min(np.minimum(p - b.lo, b.hi - p))))
        return best

    def inside(self, p: Sequence[float]) -> bool:
        t = self.cfg.wall_thickness / 2
        return abs(p[0]) < self.half_x - t and abs(p[1]) < self.half_y - t and 0 < p[2] < self.cfg.wall_height

    def occupancy_grid(self, resolution: float, clearance: float, z_band: Tuple[float, float]) -> "Grid":
        """2D grid of the floor plan. A cell is blocked when it lies within `clearance` (meters)
        of a box whose height range overlaps z_band widened by `clearance`. So the drone may fly
        over a short pillar when the whole path is high enough."""
        x0, y0 = -self.half_x, -self.half_y
        nx = int(math.ceil(self.cfg.size_x / resolution))
        ny = int(math.ceil(self.cfg.size_y / resolution))
        xs = x0 + (np.arange(nx) + 0.5) * resolution
        ys = y0 + (np.arange(ny) + 0.5) * resolution
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        blocked = np.zeros((nx, ny), dtype=bool)
        zlo, zhi = z_band[0] - clearance, z_band[1] + clearance
        for b in self.boxes + self.decor:
            if b.hi[2] < zlo or b.lo[2] > zhi:
                continue
            dx = np.maximum(np.maximum(b.lo[0] - X, X - b.hi[0]), 0)
            dy = np.maximum(np.maximum(b.lo[1] - Y, Y - b.hi[1]), 0)
            blocked |= np.hypot(dx, dy) < clearance
        return Grid(blocked, x0, y0, resolution)

    def plot(self, ax=None, path=None, flown=None, start=None, goal=None, title=None):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        ax = ax or plt.subplots(figsize=(6, 6))[1]
        for b in self.boxes + self.decor:
            ax.add_patch(Rectangle(b.lo[:2], b.size[0], b.size[1], color=b.color, alpha=0.9))
            if b.kind == "pillar":
                ax.text(b.center[0], b.center[1], f"{b.size[2]:.1f}", fontsize=6, ha="center", va="center")
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], "k--", lw=1, label="planned")
        if flown is not None:
            ax.plot(flown[:, 0], flown[:, 1], "m-", lw=1.5, label="flown")
        if start is not None:
            ax.scatter(*start[:2], c="g", s=60, zorder=5, label="start")
        if goal is not None:
            ax.scatter(*goal[:2], c="r", marker="*", s=120, zorder=5, label="goal")
        ax.set_xlim(-self.half_x - 0.3, self.half_x + 0.3)
        ax.set_ylim(-self.half_y - 0.3, self.half_y + 0.3)
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_title(title or f"room seed {self.cfg.seed} (numbers = pillar height, m)")
        if path is not None or start is not None:
            ax.legend(loc="upper right", fontsize=7)
        return ax


def _largest_component_fraction(grid: "Grid") -> float:
    free = ~grid.blocked
    seen = np.zeros_like(free)
    best, total = 0, int(free.sum())
    nx, ny = free.shape
    for i0, j0 in zip(*np.nonzero(free)):
        if seen[i0, j0]:
            continue
        stack, n = [(i0, j0)], 0
        seen[i0, j0] = True
        while stack:
            i, j = stack.pop(); n += 1
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < nx and 0 <= b < ny and free[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        best = max(best, n)
    return best / max(total, 1)


@dataclass
class Grid:
    blocked: np.ndarray      # (nx, ny) bool
    x0: float
    y0: float
    res: float

    def to_cell(self, x: float, y: float) -> Tuple[int, int]:
        return int((x - self.x0) // self.res), int((y - self.y0) // self.res)

    def to_world(self, i: int, j: int) -> Tuple[float, float]:
        return self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res

    def free(self, i: int, j: int) -> bool:
        return 0 <= i < self.blocked.shape[0] and 0 <= j < self.blocked.shape[1] and not self.blocked[i, j]

    def free_xy(self, x: float, y: float) -> bool:
        return self.free(*self.to_cell(x, y))
