"""
Speed experiment 2c: raster step-lane features against the exact ones on real label samples, one scene at a time (as
in closed loop).

    python scripts/bench_raster.py --data $NUPLAN_HOME/labels/train-labels-2k --scenes 100 --out results/raster_bench.json

For K = 16 (the labelled candidates) and K = 64 (them plus three copies with 0.5 m of lateral noise), prints and saves:
  error    corner signed distance (features 0-3) and centre route distance (6) [m] where the exact value is not
           clipped: median, p95, p99, max; agreement of the lane count (4) and on-route flag (5)
  timing   median and p90 ms per scene of step_lane_features, exact and raster (after 5 warmup scenes)
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffusion_planner.scorer.dataset import LabelDataset, find_samples, split_by_scenario
from diffusion_planner.scorer.lane_features import step_lane_features
from diffusion_planner.scorer.model import HORIZON
from diffusion_planner.scorer.train import to_device

WARMUP = 5


def timed(fn, device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1e3


def candidates_at(cands, k, g):
    if k == cands.shape[1]:
        return cands
    reps = [cands]
    while sum(c.shape[1] for c in reps) < k:
        noisy = cands.clone()
        noisy[..., 1] += 0.5 * torch.randn(noisy.shape[:-1], generator=g, device="cpu").to(cands.device)
        reps.append(noisy)
    return torch.cat(reps, 1)[:, :k]


def quantiles(x):
    x = x.flatten().double()
    if x.numel() == 0:
        return {}
    return {"median": x.median().item(), "p95": x.quantile(0.95).item(), "p99": x.quantile(0.99).item(),
            "max": x.max().item(), "n": x.numel()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--ks", type=int, nargs="+", default=[16, 64])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    _, val_files = split_by_scenario(find_samples(args.data), 0.1, 0)
    step = max(len(val_files) // args.scenes, 1)
    dataset = LabelDataset(val_files[::step][:args.scenes])
    g = torch.Generator().manual_seed(0)
    report = {"scenes": len(dataset), "device": args.device}
    for k in args.ks:
        corner_err, route_err, count_ok, route_ok = [], [], [], []
        ms = {"exact": [], "raster": []}
        for i in range(len(dataset)):
            sample = to_device(torch.utils.data.default_collate([dataset[i]]), args.device)
            inputs, cands = sample["inputs"], candidates_at(sample["candidates"].float(), k, g)
            exact, te = timed(lambda: step_lane_features(inputs, cands, HORIZON)["scalars"], args.device)
            raster, tr = timed(lambda: step_lane_features(inputs, cands, HORIZON, raster=True)["scalars"],
                               args.device)
            if i >= WARMUP:
                ms["exact"].append(te)
                ms["raster"].append(tr)
            keep = exact[..., 0:4].abs() < 1.99
            corner_err.append(((raster[..., 0:4] - exact[..., 0:4]).abs() * 2.0)[keep].cpu())
            keep = exact[..., 6].abs() < 1.99
            route_err.append(((raster[..., 6] - exact[..., 6]).abs() * 5.0)[keep].cpu())
            count_ok.append((raster[..., 4] == exact[..., 4]).float().flatten().cpu())
            route_ok.append((raster[..., 5] == exact[..., 5]).float().flatten().cpu())
        row = {
            "corner_err_m": quantiles(torch.cat(corner_err)),
            "route_err_m": quantiles(torch.cat(route_err)),
            "count_agree": torch.cat(count_ok).mean().item(),
            "on_route_agree": torch.cat(route_ok).mean().item(),
        }
        for name, t in ms.items():
            t = sorted(t)
            row[f"{name}_ms_median"] = statistics.median(t)
            row[f"{name}_ms_p90"] = t[int(0.9 * (len(t) - 1))]
        report[f"K{k}"] = row
        print(f"K = {k}: " + json.dumps(row, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
