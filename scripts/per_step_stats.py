"""
Statistics of the per-step label sidecar (scripts/make_step_sidecar.py), to set the per-step training options (E2 of
the per-step plan):

  - replay match rate
  - per metric: share of positive steps and of candidates with any positive step, positives by time bucket, and the
    suggested BCE pos_weight (negative / positive steps) for train.py --step-pos-weight
  - driving direction: candidates with an oncoming step that still score 1, and the 0.5 / 0 rates (keep dir6?)
  - collisions: the first at-fault object's type, and whether DP's input holds it (an agent among
    neighbor_agents_past, a static object among static_objects, within --match-radius of its current position)

    python scripts/per_step_stats.py --labels ~/nuplan/labels/train-labels-2k \
        --sidecar ~/nuplan/labels/train-labels-2k-step --max-samples 20000
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from diffusion_planner.scorer.labels import load_sample
from diffusion_planner.scorer.metrics import DIRECTION_COMPLIANCE_THRESHOLD, DIRECTION_VIOLATION_THRESHOLD
from diffusion_planner.utils.config import Config

ROOT = Path(__file__).resolve().parents[1]
# nuPlan's TrackedObjectType values; 0-2 are the agents DP's neighbor_agents_past holds
TYPE_NAMES = {0: "vehicle", 1: "pedestrian", 2: "bicycle", 3: "traffic_cone", 4: "barrier", 5: "czone_sign",
              6: "generic_object"}
AGENT_TYPES = (0, 1, 2)
BUCKETS = [(0, 1), (1, 11), (11, 21), (21, 31), (31, 41)]  # steps: current, then 1 s blocks


def failure_arrays(z):
    """[K, T] bool failure per step for each per-step label used in training."""
    return {
        "collision": z["coll_fail"].astype(np.float32) > 0,
        "drivable": z["offroad"],
        "direction": z["oncoming_run"].astype(np.float32) >= DIRECTION_COMPLIANCE_THRESHOLD,
        "ttc": z["ttc_fail"],
        "speed": z["overspeed"].astype(np.float32) > 0,
    }


def current_positions(inputs, normalizer):
    """Current (x, y) in ego's frame of DP's input agents [P, 2] and static objects [S, 2], padding dropped."""
    raw = normalizer.inverse({k: torch.from_numpy(np.asarray(inputs[k], dtype=np.float32))
                              for k in ("neighbor_agents_past", "static_objects")})
    agents = raw["neighbor_agents_past"][:, -1, :].numpy()
    statics = raw["static_objects"].numpy()
    return (agents[np.abs(agents).sum(-1) > 0, :2], statics[np.abs(statics).sum(-1) > 0, :2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--dp-args", default=str(ROOT / "checkpoints" / "args.json"))
    ap.add_argument("--max-samples", type=int, default=0, help="random subset of samples (0 = all)")
    ap.add_argument("--match-radius", type=float, default=1.0, help="[m] input object counts as the collided one")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the stats as JSON here")
    args = ap.parse_args()

    side, labels = Path(args.sidecar).expanduser(), Path(args.labels).expanduser()
    files = sorted(p for p in side.glob("*/*.npz"))
    if args.max_samples and len(files) > args.max_samples:
        files = sorted(random.Random(args.seed).sample(files, args.max_samples))
    normalizer = Config(args.dp_args, guidance_fn=None).observation_normalizer

    n_samples = n_match = 0
    pos_steps, pos_cands, n_steps, n_cands = {}, {}, 0, 0
    pos_bucket = {}
    direction = {"oncoming_but_pass": 0, "half": 0, "zero": 0, "any_oncoming": 0}
    collisions = {}  # type name -> [count, in DP's input]
    for f in files:
        z = np.load(f)
        n_samples += 1
        if not bool(z["match"]):
            continue
        n_match += 1
        fails = failure_arrays(z)
        K, T = fails["collision"].shape
        n_steps += K * T
        n_cands += K
        for name, a in fails.items():
            pos_steps[name] = pos_steps.get(name, 0) + int(a.sum())
            pos_cands[name] = pos_cands.get(name, 0) + int(a.any(axis=-1).sum())
            pos_bucket.setdefault(name, [0] * len(BUCKETS))
            for b, (lo, hi) in enumerate(BUCKETS):
                pos_bucket[name][b] += int(a[:, lo:hi].sum())

        run = z["oncoming_run"].astype(np.float32).max(axis=-1)
        any_oncoming = z["oncoming"].any(axis=-1)
        direction["any_oncoming"] += int(any_oncoming.sum())
        direction["oncoming_but_pass"] += int((any_oncoming & (run < DIRECTION_COMPLIANCE_THRESHOLD)).sum())
        direction["half"] += int(((run >= DIRECTION_COMPLIANCE_THRESHOLD) & (run < DIRECTION_VIOLATION_THRESHOLD)).sum())
        direction["zero"] += int((run >= DIRECTION_VIOLATION_THRESHOLD).sum())

        hit = z["coll_type"] >= 0
        if hit.any():
            agents, statics = current_positions(load_sample(labels / f.parent.name / f.name)["inputs"], normalizer)
            for k in np.flatnonzero(hit):
                t = int(z["coll_type"][k])
                pool = agents if t in AGENT_TYPES else statics
                d = np.linalg.norm(pool - z["coll_xy"][k], axis=-1).min() if len(pool) else np.inf
                c = collisions.setdefault(TYPE_NAMES.get(t, str(t)), [0, 0])
                c[0] += 1
                c[1] += int(d <= args.match_radius)

    stats = {
        "samples": n_samples, "matched": n_match, "match_rate": n_match / max(n_samples, 1),
        "per_metric": {
            name: {"step_rate": pos_steps[name] / n_steps, "candidate_rate": pos_cands[name] / n_cands,
                   "pos_weight": (n_steps - pos_steps[name]) / max(pos_steps[name], 1),
                   "positives_by_bucket": dict(zip([f"{lo}-{hi - 1}" for lo, hi in BUCKETS], pos_bucket[name]))}
            for name in pos_steps},
        "direction": {k: v / n_cands for k, v in direction.items()},
        "collisions": {k: {"candidates": v[0], "in_dp_input": v[1], "in_dp_input_rate": v[1] / v[0]}
                       for k, v in sorted(collisions.items(), key=lambda kv: -kv[1][0])},
    }
    print(json.dumps(stats, indent=1))
    weights = [stats["per_metric"][m]["pos_weight"] for m in ("collision", "drivable", "direction", "ttc")]
    # Full balancing (neg / pos) over-predicts failures and skews the candidate-level probabilities; the square root
    # is the milder default to start from
    print("balanced --step-pos-weight " + " ".join(f"{w:.1f}" for w in weights))
    print("suggested --step-pos-weight " + " ".join(f"{np.sqrt(w):.1f}" for w in weights))
    if args.out:
        Path(args.out).write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
