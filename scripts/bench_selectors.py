"""Clean per-step timing of each verifier's selection pieces, one process, idle GPU, B = 1 as in simulation.

Run from the repo root:  python scripts/bench_selectors.py --ckpts w6=<best.pt> S1=<best.pt> S1EP=<best.pt> --out results/runtime_selectors_micro.csv
Per checkpoint and K, over cached test scenes (median and p90 after warmup):
    sample_ms          DP's sampling of K candidates (same for every selector; for scale)
    verifier_full_ms   verifier.forward with its own DP encoder pass (baseline)
    verifier_enc_ms    verifier.forward reusing the sampler's encoding
    lane_ms            S1's step_lane_features alone (inside verifier_*)
    route_prog_ms      S1-EP's route_progress on CPU (added by verifier_ep_cv, computed raw)

Experiment 1 (no training data):
    python scripts/bench_selectors.py --ckpts S1EP=checkpoints/s1_ep_cv_seed0.pt --ep-cv S1EP \
        --cache_dir /path/to/nuplan/cache/test_diversity --K 16 --out results/speed1.csv
Also times the actual selector with/without reuse and requires matching logits and picks. Encoder weights and
buffers must match exactly. --device cpu is useful for correctness only, not the GPU speed comparison.
"""
import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sample_diversity import NUPLAN_HOME, load_model, load_scenes, to_inputs  # noqa: E402

from diffusion_planner.scorer.lane_features import step_lane_features
from diffusion_planner.scorer.model import HORIZON
from diffusion_planner.scorer.route_progress import route_progress
from diffusion_planner.scorer.sampling import sample_candidates
from diffusion_planner.scorer.selectors import SelectionContext, VerifierExpertProgressSelector, VerifierSelector


def timed(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return r, 1000 * (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    ap.add_argument("--K", type=int, nargs="+", default=[4, 16, 64])
    ap.add_argument("--num_scenes", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--ep-cv", nargs="*", default=[], help="checkpoint names using S1-EP's computed progress selector")
    ap.add_argument("--cache_dir", default=os.path.join(NUPLAN_HOME, "cache", "test_diversity"))
    ap.add_argument("--args_file", default=str(ROOT / "checkpoints" / "args.json"))
    ap.add_argument("--dp_ckpt", default=str(ROOT / "checkpoints" / "model.pth"))
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.num_scenes < 1 or args.warmup < 0 or any(k < 1 for k in args.K):
        ap.error("num_scenes and K must be positive; warmup must be nonnegative")
    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable; fix GPU access for timing, or use --device cpu for correctness only")
    ckpts = {}
    for spec in args.ckpts:
        name, sep, path = spec.partition("=")
        if not name or not sep or not Path(path).is_file() or name in ckpts:
            ap.error(f"expected a unique name=existing_checkpoint_path, got {spec}")
        ckpts[name] = path
    if set(args.ep_cv) - ckpts.keys():
        ap.error("--ep-cv names must also appear in --ckpts")
    config, dp = load_model(args.args_file, args.dp_ckpt, dev)
    scenes, _, _ = load_scenes(args.cache_dir, config)
    scenes = scenes[:args.num_scenes]
    selectors = {}
    for name, path in ckpts.items():
        cls = VerifierExpertProgressSelector if name in args.ep_cv else VerifierSelector
        extra = {"raw_source": "computed"} if name in args.ep_cv else {}
        selector = cls(path, args.args_file, device=dev, **extra)
        selector.configure_sampler_encoder(dp.encoder)
        selectors[name] = selector
    hardware = torch.cuda.get_device_name() if dev == "cuda" else "CPU (correctness only)"
    print(f"[bench] {len(scenes)} scenes, K={args.K}, {hardware}, models {list(selectors)}", flush=True)

    rows = []
    with torch.no_grad():
        for K in args.K:
            for name, selector in selectors.items():
                torch.manual_seed(args.seed)
                m = selector._model
                max_logit_error, pick_matches = 0.0, 0
                t = {k: [] for k in ("sample_ms", "verifier_full_ms", "verifier_enc_ms", "lane_ms", "route_prog_ms",
                                     "select_full_ms", "select_enc_ms")}
                for i, scene in enumerate([scenes[0]] * args.warmup + scenes):
                    inputs = config.observation_normalizer(to_inputs([scene], dev))
                    (cand, enc), ts = timed(lambda: sample_candidates(dp, inputs, K, 1.5, return_encoding=True), dev)
                    plans = cand[:, :, 0].float()
                    car = SimpleNamespace(rear_axle_velocity_2d=SimpleNamespace(x=float(scene["ego_current_state"][4])))
                    planner_input = SimpleNamespace(history=SimpleNamespace(
                        current_state=[SimpleNamespace(dynamic_car_state=car)]))
                    full_context = SelectionContext(inputs=inputs, planner_input=planner_input)
                    enc_context = SelectionContext(inputs=inputs, planner_input=planner_input, encoding=enc)
                    calls = {
                        "full": lambda: m(inputs, plans),
                        "enc": lambda: m(inputs, plans, encoding=enc),
                        "select_full": lambda: selector.select(cand, full_context),
                        "select_enc": lambda: selector.select(cand, enc_context),
                    }
                    # Alternate order to avoid always giving the reused path the warmer GPU.
                    order = list(calls) if i % 2 == 0 else list(reversed(calls))
                    measured = {key: timed(calls[key], dev) for key in order}
                    full, tf = measured["full"]
                    reused, te = measured["enc"]
                    torch.testing.assert_close(full, reused, atol=1e-5, rtol=1e-5)
                    pick_full, tsf = measured["select_full"]
                    pick_enc, tse = measured["select_enc"]
                    if not torch.equal(pick_full, pick_enc):
                        raise RuntimeError(f"{name} K={K} scene={i}: encoding reuse changed the pick")
                    tl = float("nan")
                    if m.arch == "timestep" and m.step_lane != "none":
                        _, tl = timed(lambda: step_lane_features(inputs, plans, HORIZON, segments=False), dev)
                    def rp():
                        rl, pl = inputs["route_lanes"].cpu().numpy(), cand[:, :, 0].cpu().numpy()
                        return [route_progress(rl[b], pl[b]) for b in range(len(pl))]
                    _, tr = timed(rp, dev)
                    if i >= args.warmup:
                        pick_matches += 1
                        max_logit_error = max(max_logit_error, float((full - reused).abs().max()))
                        for k, v in zip(t, (ts, tf, te, tl, tr, tsf, tse)):
                            t[k].append(v)
                row = {"model": name, "K": K, "scenes": len(scenes), "pick_matches": pick_matches,
                       "max_logit_error": max_logit_error, "device": dev, "hardware": hardware,
                       "torch_version": torch.__version__, "seed": args.seed, "warmup": args.warmup,
                       "checkpoint": ckpts[name], "cache_dir": args.cache_dir,
                       "selector": "verifier_ep_cv" if name in args.ep_cv else "verifier"}
                for k, v in t.items():
                    row[k] = float(np.median(v))
                    row[k.replace("_ms", "_p90_ms")] = float(np.percentile(v, 90))
                rows.append(row)
                print("[bench] " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                             for k, v in row.items()), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"[bench] wrote {args.out}")


if __name__ == "__main__":
    main()
