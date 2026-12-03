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
