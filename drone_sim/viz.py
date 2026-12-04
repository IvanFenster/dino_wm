"""[ARPL-WM] Plots and videos for drone dataset episodes (used by the notebook). New for this fork."""
from __future__ import annotations

import numpy as np

MODE_COLORS = {"planned": "tab:blue", "detour": "tab:orange", "explore": "tab:purple"}


def plot_episode(room, ep: dict, ax=None, title: str | None = None):
    """Top-down view: planned paths (dashed), flown track (follower steps solid, random steps dotted
    red), leg goals (stars), start (green), first collision (black x)."""
    import matplotlib.pyplot as plt
    ax = room.plot(ax=ax or plt.subplots(figsize=(6, 6))[1], title=title or "")
    m = ep["meta"]
    for leg in np.unique(ep["path_leg"]):
        p = ep["path_xyz"][ep["path_leg"] == leg]
        ax.plot(p[:, 0], p[:, 1], "k--", lw=0.8, alpha=0.6)
    xy = ep["state"][:, :2]
    pol = np.r_[ep["policy"], ep["policy"][-1:]] if len(ep["policy"]) else np.zeros(len(xy))
    for t in range(len(xy) - 1):
        ax.plot(xy[t:t + 2, 0], xy[t:t + 2, 1], color="red" if pol[t] else MODE_COLORS[m["mode"]],
                ls=":" if pol[t] else "-", lw=2)
    ax.scatter(*xy[0], c="g", s=70, zorder=6)
    for leg in m["legs"]:
        ax.scatter(leg["goal"][0], leg["goal"][1], marker="*", s=180, zorder=6,
                   c="gold" if leg["reached_step"] is not None else "r", edgecolors="k")
        if leg["leg"] == 0:
            ax.plot([leg["start"][0], leg["goal"][0]], [leg["start"][1], leg["goal"][1]], color="gray", lw=0.6)
    if m["first_collision_step"] is not None:
        ax.scatter(*xy[m["first_collision_step"] + 1], marker="x", c="k", s=120, zorder=7)
    vis = {True: "goal visible at start", False: "goal hidden at start", None: "no goal"}[m["goal_visible_start"]]
    ax.set_title(title or f"{m['mode']} | {m['outcome']} | {vis} | {m['steps']} steps, {m['legs_reached']} goals reached",
                 fontsize=9)
    return ax


def episode_video_frames(ep: dict, max_depth_shown: float = 20.0) -> list:
    """RGB | depth (viridis, 0..max_depth_shown m) side by side, with step labels drawn on top."""
    import matplotlib.cm as cm
    from PIL import Image, ImageDraw
    d = np.clip(ep["depth"].astype(np.float32) / max_depth_shown, 0, 1)
    d = (cm.viridis(d)[..., :3] * 255).astype(np.uint8)
    frames = []
    for t in range(len(ep["rgb"])):
        im = Image.fromarray(np.concatenate([ep["rgb"][t], d[t]], axis=1))
        draw = ImageDraw.Draw(im)
        pol = "random" if t > 0 and ep["policy"][t - 1] else "follower"
        coll = " COLLISION" if t > 0 and ep["collision"][t - 1] else ""
        g = ep["goal_geodesic"][t]
        txt = f"t={t / 10:.1f}s leg {ep['leg'][t]} {pol}{coll}\ngoal {'seen' if ep['goal_visible'][t] else 'hidden'}"
        txt += f", path {g:.1f} m" if np.isfinite(g) else ""
        draw.text((4, 4), txt, fill=(255, 255, 255))
        frames.append(np.asarray(im))
    return frames


def coverage_map(room, states, cell: float = 0.5, title: str = ""):
    """How evenly a set of episodes covers the room. `states`: list of (T, 13) state arrays.
    Left: frames per cell (log color). Right: how many of 8 heading directions (45 degree bins) were seen
    in each cell; 8 = the place was seen from every direction. Gray = never visited."""
    import matplotlib.pyplot as plt
    hx, hy = room.cfg.size_x / 2, room.cfg.size_y / 2
    nx, ny = int(np.ceil(2 * hx / cell)), int(np.ceil(2 * hy / cell))
    visits = np.zeros((nx, ny))
    heads = np.zeros((nx, ny, 8), bool)
    for s in states:
        s = np.asarray(s)
        i = np.clip(((s[:, 0] + hx) / cell).astype(int), 0, nx - 1)
        j = np.clip(((s[:, 1] + hy) / cell).astype(int), 0, ny - 1)
        w, x, y, z = s[:, 3], s[:, 4], s[:, 5], s[:, 6]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        b = ((yaw + np.pi) / (np.pi / 4)).astype(int) % 8
        np.add.at(visits, (i, j), 1)
        heads[i, j, b] = True
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    ext = [-hx, hx, -hy, hy]
    v = np.where(visits > 0, visits, np.nan)
    for ax, data, label, kw in [(axes[0], v, "frames per cell", dict(norm=__import__("matplotlib.colors").colors.LogNorm())),
                                (axes[1], np.where(visits > 0, heads.sum(-1), np.nan), "headings seen (of 8)",
                                 dict(vmin=1, vmax=8, cmap="viridis"))]:
        ax.set_facecolor("0.85")
        im = ax.imshow(data.T, origin="lower", extent=ext, **kw)
        for bx in room.boxes:
            if bx.kind != "wall":
                c, sz = bx.center, bx.size
                ax.add_patch(plt.Rectangle((c[0] - sz[0] / 2, c[1] - sz[1] / 2), sz[0], sz[1], fc="k", alpha=0.6))
        plt.colorbar(im, ax=ax, fraction=0.046, label=label)
        ax.set_xlim(-hx, hx); ax.set_ylim(-hy, hy); ax.set_aspect("equal")
    free = np.array([[room.point_clearance(np.array([-hx + (a + .5) * cell, -hy + (b2 + .5) * cell, 1.5])) > 0.25
                      for b2 in range(ny)] for a in range(nx)])
    cov = (visits[free] > 0).mean()
    full = (heads.sum(-1)[free] >= 6).mean()
    axes[0].set_title(f"{title} {len(states)} episodes: {100 * cov:.0f}% of free cells visited")
    axes[1].set_title(f"{100 * full:.0f}% of free cells seen from 6+ of 8 headings")
    plt.tight_layout()
    return fig, {"visited_fraction": float(cov), "six_headings_fraction": float(full)}
