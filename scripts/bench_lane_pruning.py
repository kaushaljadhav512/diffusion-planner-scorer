"""Experiment 2(a): dense versus conservatively pruned scalar lane features for S1-EP.

Both selector paths reuse the sampler's encoding (experiment 1). Pruning costs, including GPU synchronization
for variable-size packing, are included in the pruned timing. No training labels or retraining are needed.
Writes summary CSV plus <out stem>_scenes.csv with individual scene timings and correctness checks.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from bench_selectors import timed
from sample_diversity import NUPLAN_HOME, ROOT, load_model, load_scenes, to_inputs
from diffusion_planner.scorer.lane_features import step_lane_features
from diffusion_planner.scorer.model import HORIZON
from diffusion_planner.scorer.sampling import sample_candidates
from diffusion_planner.scorer.selectors import SelectionContext, VerifierExpertProgressSelector


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path for each S1-EP checkpoint")
    ap.add_argument("--K", type=int, nargs="+", default=[16, 64])
    ap.add_argument("--num_scenes", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cache_dir", default=str(Path(NUPLAN_HOME) / "cache/test_diversity"))
    ap.add_argument("--args_file", default=str(ROOT / "checkpoints/args.json"))
    ap.add_argument("--dp_ckpt", default=str(ROOT / "checkpoints/model.pth"))
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--seed", type=int, default=0, help="candidate sampling seed; independent of checkpoint seed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.num_scenes < 1 or args.warmup < 0 or any(k < 1 for k in args.K):
        ap.error("num_scenes and K must be positive; warmup must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable; use --device cpu for correctness only, not GPU timing")
    paths = {}
    for spec in args.ckpts:
        name, sep, path = spec.partition("=")
        if not name or not sep or name in paths or not Path(path).is_file():
            ap.error(f"expected a unique name=existing_checkpoint_path, got {spec}")
        paths[name] = path

    dev = args.device
    config, dp = load_model(args.args_file, args.dp_ckpt, dev)
    scenes, _, scene_names = load_scenes(args.cache_dir, config)
    scenes, scene_names = scenes[:args.num_scenes], scene_names[:args.num_scenes]
    selectors = {}
    for name, path in paths.items():
        selector = VerifierExpertProgressSelector(path, args.args_file, device=dev, raw_source="computed")
        if selector._model.step_lane != "scalars":
            ap.error(f"{name}: this experiment requires step_lane=scalars")
        selector.configure_sampler_encoder(dp.encoder)
        selectors[name] = selector
    hardware = torch.cuda.get_device_name() if dev == "cuda" else "CPU (correctness only)"
    print(f"[pruning] {len(scenes)} scenes, K={args.K}, {hardware}; encoding reuse ON for both paths", flush=True)
    rows, per_scene = [], []
    with torch.no_grad():
        for K in args.K:
            for name, selector in selectors.items():
                torch.manual_seed(args.seed)
                model = selector._model
                measured_rows = []
                iterations = [(scene_names[0], scenes[0])] * args.warmup + list(zip(scene_names, scenes))
                for i, (scene_name, scene) in enumerate(iterations):
                    inputs = config.observation_normalizer(to_inputs([scene], dev))
                    candidates, encoding = sample_candidates(dp, inputs, K, 1.5, return_encoding=True)
                    plans = candidates[:, :, 0].float()
                    car = SimpleNamespace(rear_axle_velocity_2d=SimpleNamespace(x=float(scene["ego_current_state"][4])))
                    planner_input = SimpleNamespace(history=SimpleNamespace(
                        current_state=[SimpleNamespace(dynamic_car_state=car)]))
                    context = SelectionContext(inputs=inputs, planner_input=planner_input, encoding=encoding)

                    def select(prune):
                        model.prune_lanes = prune
                        return selector.select(candidates, context)

                    calls = {
                        "lane_dense_ms": lambda: step_lane_features(inputs, plans, HORIZON)["scalars"],
                        "lane_pruned_ms": lambda: step_lane_features(inputs, plans, HORIZON, prune=True)["scalars"],
                        "select_dense_ms": lambda: select(False),
                        "select_pruned_ms": lambda: select(True),
                    }
                    order = list(calls) if i % 2 == 0 else list(reversed(calls))
                    results = {key: timed(calls[key], dev) for key in order}
                    dense, pruned = results["lane_dense_ms"][0], results["lane_pruned_ms"][0]
                    feature_error = float((dense - pruned).abs().max())
                    if not torch.equal(dense, pruned):
                        raise RuntimeError(f"{name} K={K} scene={scene_name}: scalar features differ, max={feature_error}")
                    pick_dense, pick_pruned = results["select_dense_ms"][0], results["select_pruned_ms"][0]
                    if not torch.equal(pick_dense, pick_pruned):
                        raise RuntimeError(f"{name} K={K} scene={scene_name}: pruning changed the pick")
                    # Check raw verifier outputs separately, outside all reported timings.
                    model.prune_lanes = False
                    logits_dense = model(inputs, plans, encoding=encoding)
                    model.prune_lanes = True
                    logits_pruned = model(inputs, plans, encoding=encoding)
                    torch.testing.assert_close(logits_dense, logits_pruned, atol=1e-5, rtol=1e-5)
                    if i >= args.warmup:
                        record = {"model": name, "K": K, "scene": scene_name, "sampling_seed": args.seed,
                                  "max_feature_error": feature_error,
                                  "max_logit_error": float((logits_dense - logits_pruned).abs().max()),
                                  "pick_dense": int(pick_dense[0]), "pick_pruned": int(pick_pruned[0]),
                                  **{key: value[1] for key, value in results.items()}}
                        measured_rows.append(record)
                        per_scene.append(record)
                model.prune_lanes = False
                row = {"model": name, "K": K, "scenes": len(scenes), "feature_matches": len(measured_rows),
                       "pick_matches": len(measured_rows),
                       "max_feature_error": max(r["max_feature_error"] for r in measured_rows),
                       "max_logit_error": max(r["max_logit_error"] for r in measured_rows),
                       "encoding_reuse": True, "device": dev, "hardware": hardware,
                       "torch_version": torch.__version__, "sampling_seed": args.seed, "warmup": args.warmup,
                       "checkpoint": paths[name], "cache_dir": args.cache_dir}
                for key in calls:
                    values = [r[key] for r in measured_rows]
                    row[key] = float(np.median(values))
                    row[key.replace("_ms", "_p90_ms")] = float(np.percentile(values, 90))
                row["select_saved_ms"] = row["select_dense_ms"] - row["select_pruned_ms"]
                row["select_speedup"] = row["select_dense_ms"] / row["select_pruned_ms"]
                rows.append(row)
                print(f"[pruning] {name} K={K}: features/picks {len(measured_rows)}/{len(scenes)} match; "
                      f"lane {row['lane_dense_ms']:.3f} -> {row['lane_pruned_ms']:.3f} ms; "
                      f"select {row['select_dense_ms']:.3f} -> {row['select_pruned_ms']:.3f} ms "
                      f"({row['select_speedup']:.3f}x)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    detail = out.with_name(out.stem + "_scenes.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(per_scene).to_csv(detail, index=False)
    print(f"[pruning] wrote {out} and {detail}")


if __name__ == "__main__":
    main()
