"""Render the README demo GIFs from the records of scripts/viz/run_demo_sims.sh: one GIF per scenario, one panel per
selector (vanilla DP, pdm_sl, ps_safety), each following its own ego with the heading pointing up.

Every frame shows the map (drivable area, lane centerlines, crosswalks, the route, red / green light connectors),
the other agents, ego's driven path, the 16 candidate plans (4 s, shaded by the selector's score where it has one)
and the plan the selector executed. A box overlapping ego is drawn red. Each panel's title carries the run's final
nuPlan score, read from the simulation's aggregator output when $NUPLAN_EXP_ROOT is set.

    python scripts/viz/render_demo.py --records runs/demo --out assets/demo
    python scripts/viz/render_demo.py --records runs/demo --out assets/demo --only a2fc81fb19985d60 --frames 40
"""
import argparse
import os
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

SELECTORS = [("vanilla", "Vanilla DP"), ("pdm_sl", "PDM+SL (rule-based)"), ("ps_safety", "ps_safety (learned, ours)")]
CHALLENGE_NAME = {"nr": "non-reactive agents", "r": "reactive agents"}
SCENARIOS = {  # token: (challenge, type), as in run_demo_sims.sh
    "a2fc81fb19985d60": ("nr", "high lateral acceleration"),
    "0d3490827eb45df7": ("nr", "following lane with lead"),
    "067d36d6568657f4": ("r", "starting left turn"),
    "d417ec1ee7295c5f": ("r", "waiting for pedestrian to cross"),
}
RUN_NAME = {"vanilla": "dp_k16_first", "pdm_sl": "dp_k16_pdm_sl_noise1.5",
            "ps_safety": "dp_k16_verifier_ep_cv_ps_safety_noise1.5"}
CHALLENGE_DIR = {"nr": "closed_loop_nonreactive_agents", "r": "closed_loop_reactive_agents"}

VIEW = (-22.0, 22.0, -14.0, 40.0)   # ego frame, metres: left, right, behind, ahead
HORIZON = 80                       # plan poses drawn (8 s at 0.1 s; the selectors score the first 4 s)
HOLD = 8                           # GIF frames to pause on at each first contact
COLORS = dict(background="#f7f7f5", road="#d9d9d6", route="#c9dcef", crosswalk="#bdbdb8", centerline="#ffffff",
              red="#e0453a", green="#3aa655", ego="#1f1f1f", vehicle="#4c78a8", pedestrian="#f28e2b",
              bicycle="#b07aa1", static="#9d9d9d", contact="#e0453a", plan="#d6336c", trail="#555555")
AGENT_COLOR = {"VEHICLE": "vehicle", "PEDESTRIAN": "pedestrian", "BICYCLE": "bicycle"}


def final_score(selector: str, token: str) -> dict:
    """The run's nuPlan score and failing multiplier / TTC metrics, from the demo run's aggregator parquet."""
    root = os.environ.get("NUPLAN_EXP_ROOT")
    if not root:
        return {}
    import pandas as pd

    challenge = SCENARIOS[token][0]
    runs = sorted((Path(root) / "exp" / "simulation" / CHALLENGE_DIR[challenge] / RUN_NAME[selector] /
                   f"demo-{token}").glob("*/aggregator_metric/*weighted_average*.parquet"))
    if not runs:
        return {}
    row = pd.read_parquet(runs[-1]).query("scenario == @token").iloc[0]
    failed = [name for col, name in [("no_ego_at_fault_collisions", "at-fault collision"),
                                     ("drivable_area_compliance", "off drivable area"),
                                     ("time_to_collision_within_bound", "TTC violated")] if row[col] < 0.999]
    return {"score": 100.0 * float(row["score"]), "failed": failed}


def box_corners(x, y, heading, length, width):
    c, s = np.cos(heading), np.sin(heading)
    dx = np.array([1, 1, -1, -1]) * length / 2
    dy = np.array([1, -1, -1, 1]) * width / 2
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy], axis=-1)


class Panel:
    """One selector's record drawn into one axis, following its ego."""

    def __init__(self, ax, record: dict, title: str, score: dict):
        self.ax, self.rec = ax, record
        self.frames = record["frames"]
        headings = np.unwrap([f["ego"][2] for f in self.frames])
        kernel = np.ones(9) / 9                     # smooth the camera's rotation over about 1 s
        padded = np.pad(headings, 4, mode="edge")
        self.camera_heading = np.convolve(padded, kernel, mode="valid")
        self.trail = np.array([f["ego"][:2] for f in self.frames])
        # First step where ego's box overlaps another agent's, and where
        self.contact_from, self.contact_at = None, None
        for i, f in enumerate(self.frames):
            ego = Polygon(box_corners(*f["ego"]))
            if any(Polygon(box_corners(*a[1:6])).intersects(ego) for a in f["agents"]):
                self.contact_from, self.contact_at = i, np.array(f["ego"][:2])
                break
        self.title = title
        if score:
            outcome = ", ".join(score["failed"]) if score["failed"] else "no failures"
            self.title += f"\nscore {score['score']:.0f} / 100 ({outcome})"
        route = set(record["route"])
        polys = record["polys"]
        self.road = [p for layer in ("roadblock", "roadblock_connector", "carpark") for p in polys[layer].values()]
        self.route = [p for layer in ("roadblock", "roadblock_connector")
                      for rid, p in polys[layer].items() if str(rid) in route]
        self.crosswalks = list(polys["crosswalk"].values())
        self.lines = record["lines"]

    def to_view(self, xy, i):
        """World points [..., 2] into the camera frame of frame i (ego at the origin, heading up)."""
        ex, ey = self.frames[i]["ego"][:2]
        h = self.camera_heading[i] - np.pi / 2
        c, s = np.cos(-h), np.sin(-h)
        d = np.asarray(xy) - np.array([ex, ey])
        return np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]], axis=-1)

    def draw(self, i: int):
        ax, f = self.ax, self.frames[i]
        ax.clear()
        ax.set_facecolor(COLORS["background"])
        ax.set_xlim(VIEW[0], VIEW[1])
        ax.set_ylim(VIEW[2], VIEW[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.add_collection(PolyCollection([self.to_view(p, i) for p in self.road], facecolor=COLORS["road"],
                                         edgecolor="none", zorder=1))
        ax.add_collection(PolyCollection([self.to_view(p, i) for p in self.route], facecolor=COLORS["route"],
                                         edgecolor="none", zorder=2))
        ax.add_collection(PolyCollection([self.to_view(p, i) for p in self.crosswalks], facecolor="none",
                                         edgecolor=COLORS["crosswalk"], hatch="////", linewidth=0, zorder=3))
        normal, lit = [], {}
        for lid, line in self.lines.items():
            state = f["lights"].get(str(lid))
            (lit.setdefault(state, []) if state in ("RED", "GREEN") else normal).append(self.to_view(line, i))
        ax.add_collection(LineCollection(normal, colors=COLORS["centerline"], linewidths=0.8, linestyles=(0, (4, 4)),
                                         zorder=4))
        for state, lines in lit.items():
            ax.add_collection(LineCollection(lines, colors=COLORS[state.lower()], linewidths=1.2, alpha=0.55, zorder=4))

        # Agents; a box overlapping ego is drawn red
        ego_box = box_corners(*f["ego"])
        ego_poly = Polygon(ego_box)
        contact = False
        for kind, x, y, h, length, width, _ in f["agents"]:
            corners = box_corners(x, y, h, length, width)
            touching = Polygon(corners).intersects(ego_poly)
            contact |= touching
            color = COLORS["contact"] if touching else COLORS[AGENT_COLOR.get(kind, "static")]
            ax.fill(*self.to_view(corners, i).T, color=color, zorder=6, linewidth=0)
        collided = self.contact_from is not None and i >= self.contact_from
        if collided:
            cx, cy = self.to_view(self.contact_at, i)
            ax.scatter([cx], [cy], s=420, facecolors="none", edgecolors=COLORS["contact"], linewidths=2.2, zorder=11)

        # Ego's driven path, the K candidates (shaded by score), the executed plan, ego
        trail = self.to_view(self.trail[: i + 1], i)
        ax.plot(trail[:, 0], trail[:, 1], color=COLORS["trail"], linewidth=1.2, alpha=0.6, zorder=5)
        plans = self.to_view(f["plans"][:, :HORIZON], i)
        if f["scores"] is not None:
            s = f["scores"]
            shade = (s - s.min()) / (np.ptp(s) + 1e-9)
            colors = plt.cm.Blues(0.3 + 0.65 * shade)
        else:
            colors = [(0.42, 0.57, 0.75, 0.9)] * len(plans)   # vanilla DP ignores candidates 1-15
        ax.add_collection(LineCollection(list(plans), colors=colors, linewidths=1.1, zorder=7))
        picked = plans[f["pick"]]
        ax.plot(picked[:, 0], picked[:, 1], color=COLORS["plan"], linewidth=2.6, zorder=8, solid_capstyle="round")
        ax.fill(*self.to_view(ego_box, i).T, color=COLORS["contact"] if contact else COLORS["ego"], zorder=9)

        ax.set_title(self.title, fontsize=9, loc="left")
        status = f"t = {f['iteration'] / 10:4.1f} s   {f['speed']:4.1f} m/s"
        ax.text(0.02, 0.02, status, transform=ax.transAxes, fontsize=8, family="monospace", color="#333333",
                zorder=10)
        if collided:
            t = self.frames[self.contact_from]["iteration"] / 10
            ax.text(0.98, 0.02, f"COLLISION at {t:.1f} s", transform=ax.transAxes, fontsize=9, ha="right",
                    weight="bold", color=COLORS["contact"], zorder=10)


def render(token: str, records: Path, out: Path, step: int, fps: int, max_frames: int, dpi: int) -> Path:
    challenge, kind = SCENARIOS[token]
    recs = {sel: pickle.load(open(records / token / sel / "record.pkl", "rb")) for sel, _ in SELECTORS}
    fig, axes = plt.subplots(1, len(SELECTORS), figsize=(3.2 * len(SELECTORS), 4.4), dpi=dpi)
    fig.patch.set_facecolor("white")
    panels = [Panel(ax, recs[sel], title, final_score(sel, token)) for ax, (sel, title) in zip(axes, SELECTORS)]
    fig.suptitle(f"nuPlan Test14-hard: {kind} ({CHALLENGE_NAME[challenge]}), seed 0.   Blue: the 16 sampled plans "
                 f"(darker = higher score).   Pink: the plan executed.", fontsize=8.5, y=0.995)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.86, wspace=0.04)
    n = min(len(p.frames) for p in panels)
    frames = list(range(0, n, step))[: max_frames or None]
    for first in sorted({p.contact_from for p in panels if p.contact_from is not None}, reverse=True):
        at = min(range(len(frames)), key=lambda k: abs(frames[k] - first))   # pause on each first contact
        frames[at:at] = [first] * HOLD

    def update(k):
        for panel in panels:
            panel.draw(frames[k])
        return []

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{token}.gif"
    FuncAnimation(fig, update, frames=len(frames), blit=False).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default="runs/demo")
    ap.add_argument("--out", default="assets/demo")
    ap.add_argument("--only", help="render one token")
    ap.add_argument("--step", type=int, default=2, help="simulation steps (0.1 s) per GIF frame")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--frames", type=int, default=0, help="stop after this many GIF frames (0 = all)")
    ap.add_argument("--dpi", type=int, default=100)
    args = ap.parse_args()
    for token in SCENARIOS:
        if args.only and token != args.only:
            continue
        path = render(token, Path(args.records), Path(args.out), args.step, args.fps, args.frames, args.dpi)
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
