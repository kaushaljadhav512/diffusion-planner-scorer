"""Clean per-step timing of each verifier's selection pieces, one process, idle GPU, B = 1 as in simulation.

Run from the repo root:  python scripts/bench_selectors.py --ckpts w6=<best.pt> S1=<best.pt> S1EP=<best.pt> --out results/runtime_selectors_micro.csv
Per checkpoint and K, over cached test scenes (median and p90 after warmup):
    sample_ms          DP's sampling of K candidates (same for every selector; for scale)
    verifier_full_ms   verifier.forward with its own DP encoder pass (what the selectors do now)
    verifier_enc_ms    verifier.forward reusing the sampler's encoding
    lane_ms            S1's step_lane_features alone (inside verifier_*)
    route_prog_ms      S1-EP's route_progress on CPU (added by verifier_ep_cv, computed raw)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
from sample_diversity import NUPLAN_HOME, load_model, load_scenes, to_inputs  # noqa: E402

from diffusion_planner.scorer.lane_features import step_lane_features
from diffusion_planner.scorer.model import HORIZON, Verifier
from diffusion_planner.scorer.route_progress import route_progress
from diffusion_planner.scorer.sampling import sample_candidates


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, 1000 * (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    ap.add_argument("--K", type=int, nargs="+", default=[4, 16, 64])
    ap.add_argument("--num_scenes", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda"
    args_file = str(ROOT / "checkpoints" / "args.json")
    config, dp = load_model(args_file, str(ROOT / "checkpoints" / "model.pth"), dev)
    scenes, _, _ = load_scenes(os.path.join(NUPLAN_HOME, "cache", "test_diversity"), config)
    scenes = scenes[:args.num_scenes]
    models = {n: Verifier.load(p, args_file, device=dev).eval() for n, p in (c.split("=", 1) for c in args.ckpts)}
    print(f"[bench] {len(scenes)} scenes, K={args.K}, {torch.cuda.get_device_name()}, models {list(models)}", flush=True)

    rows = []
    with torch.no_grad():
        for K in args.K:
            for name, m in models.items():
                t = {k: [] for k in ("sample_ms", "verifier_full_ms", "verifier_enc_ms", "lane_ms", "route_prog_ms")}
                for i, scene in enumerate([scenes[0]] * args.warmup + scenes):
                    inputs = config.observation_normalizer(to_inputs([scene], dev))
                    enc = dp.encoder(inputs)["encoding"]
                    cand, ts = timed(lambda: sample_candidates(dp, inputs, K, 1.5))
                    plans = cand[:, :, 0].float()
                    _, tf = timed(lambda: m(inputs, plans))
                    _, te = timed(lambda: m(inputs, plans, encoding=enc))
                    tl = float("nan")
                    if m.arch == "timestep" and m.step_lane != "none":
                        _, tl = timed(lambda: step_lane_features(inputs, plans, HORIZON, segments=False))
                    def rp():
                        rl, pl = inputs["route_lanes"].cpu().numpy(), cand[:, :, 0].cpu().numpy()
                        return [route_progress(rl[b], pl[b]) for b in range(len(pl))]
                    _, tr = timed(rp)
                    if i >= args.warmup:
                        for k, v in zip(t, (ts, tf, te, tl, tr)):
                            t[k].append(v)
                row = {"model": name, "K": K}
                for k, v in t.items():
                    row[k] = float(np.median(v))
                    row[k.replace("_ms", "_p90_ms")] = float(np.percentile(v, 90))
                rows.append(row)
                print("[bench] " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                             for k, v in row.items()), flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"[bench] wrote {args.out}")


if __name__ == "__main__":
    main()
