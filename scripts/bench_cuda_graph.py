"""Experiment 4: eager versus CUDA graph replay of the scalar timestep network.

Both paths keep encoding reuse, eager lane pruning and NumPy/CPU route progress. No torch.compile is used.
Captures kinematic/lane projections, decoder and heads; route encoding and lane geometry remain eager.
Network timing includes replay's input/output copies. Full selection timing includes all remaining work.
Graph preparation is recorded separately, once per checkpoint/K, before warmup and measured comparisons.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from bench_selectors import timed
from sample_diversity import NUPLAN_HOME, ROOT, load_model, load_scenes, to_inputs
from diffusion_planner.scorer.cuda_graph_verifier import CudaGraphTimestepNetwork
from diffusion_planner.scorer.lane_features import step_lane_features
from diffusion_planner.scorer.model import HORIZON
from diffusion_planner.scorer.sampling import sample_candidates
from diffusion_planner.scorer.selectors import SelectionContext, VerifierExpertProgressSelector


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True, help="unique name=path for each scalar verifier checkpoint")
    ap.add_argument("--K", nargs="+", type=int, default=[16, 64])
    ap.add_argument("--num_scenes", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--graph_warmup", type=int, default=3, help="untimed network warmups before each graph capture")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache_dir", default=str(Path(NUPLAN_HOME) / "cache/test_diversity"))
    ap.add_argument("--args_file", default=str(ROOT / "checkpoints/args.json"))
    ap.add_argument("--dp_ckpt", default=str(ROOT / "checkpoints/model.pth"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.num_scenes < 1 or args.warmup < 0 or args.graph_warmup < 1 or any(k < 1 for k in args.K):
        ap.error("num_scenes, graph_warmup and K must be positive; warmup must be nonnegative")
    if not torch.cuda.is_available():
        ap.error("CUDA is required for this experiment")
    paths = {}
    for spec in args.ckpts:
        name, sep, path = spec.partition("=")
        if not name or not sep or name in paths or not Path(path).is_file():
            ap.error(f"expected a unique name=existing_checkpoint_path, got {spec}")
        paths[name] = path
    dev = "cuda"
    config, dp = load_model(args.args_file, args.dp_ckpt, dev)
    scenes, _, names = load_scenes(args.cache_dir, config)
    scenes, names = scenes[:args.num_scenes], names[:args.num_scenes]
    if not scenes:
        ap.error("No cached scenes found")
    selectors = {}
    for name, path in paths.items():
        selector = VerifierExpertProgressSelector(path, args.args_file, device=dev, raw_source="computed",
                                                  reuse_encoding=True, prune_lanes=True)
        selector.configure_sampler_encoder(dp.encoder)
        selectors[name] = selector
    hardware = torch.cuda.get_device_name()
    print(f"[cuda-graph] {len(scenes)} scenes, K={args.K}, {hardware}; encoding reuse + pruning ON, "
          "CPU progress retained, lane compilation OFF", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, per_scene, preparation = [], [], []
    status = {"completed": False, "failure": None, "arguments": vars(args), "hardware": hardware,
              "torch_version": torch.__version__, "encoding_reuse": True, "prune_lanes": True,
              "compile_lanes": False, "progress_backend": "numpy", "network_backend": "cuda_graph",
              "capture_scope": "kinematic/lane projections, timestep decoder and heads",
              "eager_scope": "scene/route encoding, lane geometry, CPU progress and final selection"}

    def save():
        # A failed rerun must replace old successful tables, even before its first capture or measurement.
        pd.DataFrame(rows, columns=None if rows else ["model", "K", "scenes"]).to_csv(out, index=False)
        pd.DataFrame(per_scene, columns=None if per_scene else ["model", "K", "scene"]).to_csv(
            out.with_name(out.stem + "_scenes.csv"), index=False)
        pd.DataFrame(preparation, columns=None if preparation else ["model", "K", "prepare_ms"]).to_csv(
            out.with_name(out.stem + "_preparation.csv"), index=False)
        status["completed_groups"] = len(rows)
        status["measured_comparisons"] = len(per_scene)
        status["graph_captures"] = len(preparation)
        out.with_name(out.stem + "_status.json").write_text(json.dumps(status, indent=2) + "\n")

    location = "initialization"
    save()
    try:
        with torch.no_grad():
            for K in args.K:
                for name, selector in selectors.items():
                    torch.manual_seed(args.seed)
                    model = selector._model
                    model.timestep_runner = None
                    runner = CudaGraphTimestepNetwork(model)
                    measured = []
                    iterations = [(names[0], scenes[0])] * args.warmup + list(zip(names, scenes))
                    for i, (scene_name, scene) in enumerate(iterations):
                        location = f"{name} K={K} iteration={i} scene={scene_name}"
                        inputs = config.observation_normalizer(to_inputs([scene], dev))
                        candidates, encoding = sample_candidates(dp, inputs, K, 1.5, return_encoding=True)
                        plans = candidates[:, :, 0].float()
                        car = SimpleNamespace(rear_axle_velocity_2d=SimpleNamespace(x=float(scene["ego_current_state"][4])))
                        planner_input = SimpleNamespace(history=SimpleNamespace(
                            current_state=[SimpleNamespace(dynamic_car_state=car)]))
                        context = SelectionContext(inputs=inputs, planner_input=planner_input, encoding=encoding)
                        # Precompute inputs only for the isolated network comparison, outside its timed region.
                        # Both timed full-selector calls recompute encode() and lane features themselves.
                        memory, mask = model.encode(inputs, encoding)
                        scalars = step_lane_features(inputs, plans, HORIZON, prune=True)["scalars"]
                        network_inputs = (memory, mask, plans, scalars)
                        if i == 0:
                            capture = runner.prepare(*network_inputs, warmup=args.graph_warmup)
                            preparation.append({"model": name, "scene": scene_name, **capture})
                            save()
                            print(f"[cuda-graph] {name} K={K}: prepared graph in {capture['prepare_ms']:.1f} ms",
                                  flush=True)

                        def select(graph):
                            model.timestep_runner = runner if graph else None
                            return selector.select(candidates, context)

                        calls = {
                            "network_eager_ms": lambda: runner.eager(*network_inputs),
                            "network_graph_ms": lambda: runner(*network_inputs),
                            "select_eager_ms": lambda: select(False),
                            "select_graph_ms": lambda: select(True),
                        }
                        order = list(calls) if i % 2 == 0 else list(reversed(calls))
                        results = {key: timed(calls[key], dev) for key in order}
                        eager, replay = results["network_eager_ms"][0], results["network_graph_ms"][0]
                        torch.testing.assert_close(replay, eager, atol=1e-5, rtol=1e-5)
                        pick_eager, pick_graph = results["select_eager_ms"][0], results["select_graph_ms"][0]
                        torch.testing.assert_close(pick_graph, pick_eager, atol=0, rtol=0)
                        # Verify complete forward paths too, including the feature and encoding integration.
                        model.timestep_runner = None
                        full_eager = model(inputs, plans, encoding=encoding, return_aux=True)
                        model.timestep_runner = runner
                        full_graph = model(inputs, plans, encoding=encoding, return_aux=True)
                        torch.testing.assert_close(full_graph, full_eager, atol=1e-5, rtol=1e-5)
                        assert model.prune_lanes
                        if i >= args.warmup:
                            record = {"model": name, "K": K, "scene": scene_name, "sampling_seed": args.seed,
                                      "max_logit_error": float((full_eager[0] - full_graph[0]).abs().max()),
                                      "logits_bitwise_equal": torch.equal(full_eager[0], full_graph[0]),
                                      "max_aux_error": max(float((full_eager[1][key] - full_graph[1][key]).abs().max())
                                                           for key in full_eager[1]),
                                      "aux_bitwise_equal": all(torch.equal(full_eager[1][key], full_graph[1][key])
                                                                for key in full_eager[1]),
                                      "pick_eager": int(pick_eager[0]), "pick_graph": int(pick_graph[0]),
                                      **{key: value[1] for key, value in results.items()}}
                            measured.append(record)
                            per_scene.append(record)
                    model.timestep_runner = None
                    row = {"model": name, "K": K, "scenes": len(measured), "logit_matches": len(measured),
                           "aux_matches": len(measured), "pick_matches": len(measured),
                           "logit_bitwise_matches": sum(r["logits_bitwise_equal"] for r in measured),
                           "aux_bitwise_matches": sum(r["aux_bitwise_equal"] for r in measured),
                           "max_logit_error": max(r["max_logit_error"] for r in measured),
                           "max_aux_error": max(r["max_aux_error"] for r in measured),
                           "encoding_reuse": True, "prune_lanes": True, "compile_lanes": False,
                           "progress_backend": "numpy", "network_backend": "cuda_graph",
                           "hardware": hardware, "torch_version": torch.__version__,
                           "sampling_seed": args.seed, "warmup": args.warmup, "graph_prepare_ms": capture["prepare_ms"],
                           "checkpoint": paths[name], "cache_dir": args.cache_dir}
                    for key in calls:
                        values = [r[key] for r in measured]
                        row[key] = float(np.median(values))
                        row[key.replace("_ms", "_p90_ms")] = float(np.percentile(values, 90))
                    row["select_saved_ms"] = row["select_eager_ms"] - row["select_graph_ms"]
                    row["select_speedup"] = row["select_eager_ms"] / row["select_graph_ms"]
                    rows.append(row)
                    save()
                    print(f"[cuda-graph] {name} K={K}: logits/aux/picks {len(measured)}/{len(scenes)} pass; "
                          f"max logit error {row['max_logit_error']:.3g}; "
                          f"network {row['network_eager_ms']:.3f} -> {row['network_graph_ms']:.3f} ms; "
                          f"select {row['select_eager_ms']:.3f} -> {row['select_graph_ms']:.3f} ms "
                          f"({row['select_speedup']:.3f}x)", flush=True)
        status["completed"] = True
    except Exception as error:
        status["failure"] = {"location": location, "message": str(error)}
        raise
    finally:
        save()
        for selector in selectors.values():
            selector._model.timestep_runner = None
    print(f"[cuda-graph] wrote {out}, _scenes.csv, _preparation.csv and _status.json")


if __name__ == "__main__":
    main()
