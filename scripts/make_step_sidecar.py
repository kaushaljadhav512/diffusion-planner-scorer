"""
Per-step label sidecar (train.py --sidecar ... --step-weight): for every label sample, PDM's per-step collision,
drivable-area, driving-direction, TTC and speed-limit labels of its 16 candidates, from an offline replay of the label
run's simulation logs. No simulation and no GPU.

Per scenario, the replay rebuilds what the label run's driver (PDMSpeedLimitSelector's PDMCandidateScorer) saw: a
fresh scorer initialized from the scenario's route and map, then every logged iteration in order. Recorded iterations
(the label files, every 5th) are rescored from the saved candidates with PerStepPDMScorer; the others only update the
observation, because PDMObservation accumulates the objects ego overlaps (collided_track_ids) and the label run
updated it every step. Each sample's per-step labels, reduced PDM's way (metrics.reduce_per_step), must reproduce its
stored metrics_cv; samples that do not are written with match = False and counted in the report.

Writes <out>/<scenario dir>/<iteration>.npz, mirroring the label dir:

    coll_fail     [K, T] float16  at-fault failure per step: 0, 0.5 static object, 1 agent
    contact       [K, T] bool     not-at-fault contact
    offroad       [K, T] bool     a corner of ego's box off the drivable area
    multiple_lanes[K, T] bool
    oncoming      [K, T] bool     ego's centre outside every on-route polygon
    oncoming_run  [K, T] float16  metres driven so far in the current oncoming stretch (direction: >= 2 m fails)
    ttc_fail      [K, T] bool
    ttc_offset    [K, T] int8     first failing TTC projection (0, 0.3, 0.6, 0.9 s -> 0..3), 4 none
    overspeed     [K, T] float16  m/s, 0 at step 0
    coll_type     [K]    int8     first at-fault object's TrackedObjectType value, -1 none
    coll_xy       [K, 2] float32  its current centre in ego's frame (DP's input frame), NaN none
    match         bool            the reduction reproduces metrics_cv (metrics.COMPARED columns)
    max_diff      float32         largest absolute difference over those columns

T = 41 (the current state, then the 40 LQR-tracked poses PDM scores). A report goes to <out>/_report.json.

    python scripts/make_step_sidecar.py --labels ~/nuplan/labels/train-labels-2k \
        --simlog $NUPLAN_EXP_ROOT/exp/simulation/closed_loop_nonreactive_agents/dp_k16_label_noise1.5/train-labels-2k/2026-11-01-21-02-35/simulation_log \
        --out ~/nuplan/labels/train-labels-2k-step --workers 10
    ... --max-scenarios 10 --seed 0     # E0: check the replay on a few scenarios first
"""
import argparse
import glob
import json
import random
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

MAP_RADIUS = 50.0      # as LabelRecorder's driver
PROPOSAL_POSES = 40
TOLERANCE = 1e-4       # metrics_cv is stored as float32


def find_log(simlog: str, scen_dir: Path):
    log, token, _ = scen_dir.name.split("__", 2)
    hits = glob.glob(str(Path(simlog) / "*" / "*" / log / token / f"{token}.msgpack.xz"))
    return Path(hits[0]) if hits else None


def to_ego_frame(xy: np.ndarray, ego_state) -> np.ndarray:
    """[K, 2] global points into the frame of ego's rear axle (DP's input frame), NaN rows stay NaN."""
    x0, y0, h0 = ego_state.rear_axle.serialize()
    d = xy - np.array([x0, y0])
    c, s = np.cos(h0), np.sin(h0)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=-1)


def pack(per_step, ego_state, match: bool, max_diff: float):
    return dict(
        coll_fail=per_step["coll_fail"].astype(np.float16),
        contact=per_step["contact"],
        offroad=per_step["offroad"],
        multiple_lanes=per_step["multiple_lanes"],
        oncoming=per_step["oncoming"],
        oncoming_run=per_step["oncoming_run"].astype(np.float16),
        ttc_fail=per_step["ttc_fail"],
        ttc_offset=per_step["ttc_offset"],
        overspeed=per_step["overspeed"].astype(np.float16),
        coll_type=per_step["coll_type"],
        coll_xy=to_ego_frame(per_step["coll_xy"], ego_state).astype(np.float32),
        match=np.bool_(match),
        max_diff=np.float32(max_diff),
    )


def load_on_cpu():
    """The logs pickle the planner, DP's CUDA tensors included; load them on the CPU (the replay never uses them)."""
    import io

    import torch
    import torch.storage

    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)


def one_scenario(job):
    scen_dir, simlog, out = job
    load_on_cpu()
    try:
        return replay(scen_dir, simlog, Path(out))
    except Exception:
        return {"scenario": scen_dir.name, "written": 0, "matched": 0, "error": traceback.format_exc(limit=5)}


def replay(scen_dir: Path, simlog: str, out: Path):
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_log import SimulationLog

    from diffusion_planner.scorer.labels import load_sample
    from diffusion_planner.scorer.metrics import COMPARED, from_pdm, reduce_per_step
    from diffusion_planner.scorer.pdm_scoring import PDMCandidateScorer

    result = {"scenario": scen_dir.name, "written": 0, "matched": 0, "mismatches": [], "missing": []}
    path = find_log(simlog, scen_dir)
    if path is None:
        result["error"] = "no simulation log"
        return result
    labels = {int(f.stem): f for f in scen_dir.glob("*.npz") if not f.stem.endswith(".tmp")}
    simulation_log = SimulationLog.load_data(path)
    scenario, history = simulation_log.scenario, simulation_log.simulation_history.data
    history = sorted(history, key=lambda s: s.iteration.index)
    if history[0].iteration.index not in labels:
        # The scorer's first score() call builds the route correction and centerline; without it the replay differs
        result["error"] = f"no label at the first iteration {history[0].iteration.index}"
        return result

    scorer = PDMCandidateScorer(map_radius=MAP_RADIUS, proposal_poses=PROPOSAL_POSES, per_step=True)
    scorer.initialize(PlannerInitialization(
        route_roadblock_ids=scenario.get_route_roadblock_ids(),
        mission_goal=scenario.get_mission_goal(),
        map_api=scenario.map_api,
    ))
    (out / scen_dir.name).mkdir(parents=True, exist_ok=True)
    seen = set()
    for sample in history:
        it = sample.iteration.index
        buffer = SimulationHistoryBuffer.initialize_from_list(
            buffer_size=1, ego_states=[sample.ego_state], observations=[sample.observation], sample_interval=0.1)
        planner_input = PlannerInput(iteration=sample.iteration, history=buffer,
                                     traffic_light_data=list(sample.traffic_light_status))
        if it not in labels:
            # As the label run's driver, which scored (and so updated its observation) at every iteration
            scorer._update_observation(sample.ego_state, planner_input)
            continue
        seen.add(it)
        s = load_sample(labels[it])
        scorer.score(planner_input, s["candidates"].astype(np.float64))
        replayed = from_pdm(scorer.last_metrics(), scorer.speed_limit_compliance())
        per_step = scorer.per_step()
        reduced = reduce_per_step(per_step)
        stored = np.asarray(s["metrics_cv"], dtype=np.float64)
        # Two checks: the replay reproduces the label run, and the per-step arrays reproduce the replay
        diff = max(np.abs(replayed[:, COMPARED] - stored[:, COMPARED]).max(),
                   np.abs(reduced[:, COMPARED] - replayed[:, COMPARED]).max())
        match = bool(diff <= TOLERANCE)
        np.savez_compressed(out / scen_dir.name / f"{labels[it].stem}.npz",
                            **pack(per_step, sample.ego_state, match, diff))
        result["written"] += 1
        result["matched"] += int(match)
        if not match:
            cols = [int(c) for c in COMPARED if np.abs(replayed[:, c] - stored[:, c]).max() > TOLERANCE
                    or np.abs(reduced[:, c] - replayed[:, c]).max() > TOLERANCE]
            result["mismatches"].append({"iteration": it, "max_diff": float(diff), "columns": cols})
    result["missing"] = sorted(set(labels) - seen)  # label files with no logged iteration
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--simlog", required=True, help="the label run's simulation_log dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10, help="log decompression is memory-heavy: about 1-2 GB each")
    ap.add_argument("--max-scenarios", type=int, default=0, help="replay only this many scenarios (0 = all)")
    ap.add_argument("--seed", type=int, default=0, help="which scenarios --max-scenarios picks")
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in Path(args.labels).expanduser().iterdir() if d.is_dir())
    if args.max_scenarios:
        dirs = sorted(random.Random(args.seed).sample(dirs, min(args.max_scenarios, len(dirs))))
    jobs = [(d, args.simlog, str(out)) for d in dirs]

    start, results = time.time(), []
    with Pool(args.workers, maxtasksperchild=20) as pool:
        for n, r in enumerate(pool.imap_unordered(one_scenario, jobs)):
            results.append(r)
            if n % 50 == 0 or n == len(jobs) - 1:
                written = sum(x["written"] for x in results)
                matched = sum(x["matched"] for x in results)
                print(f"[step-sidecar] {n + 1}/{len(jobs)} scenarios, {written} samples, {matched} match, "
                      f"{time.time() - start:.0f} s", flush=True)

    written = sum(r["written"] for r in results)
    matched = sum(r["matched"] for r in results)
    errors = [r for r in results if r.get("error")]
    columns = {}
    for r in results:
        for m in r.get("mismatches", []):
            for c in m["columns"]:
                columns[c] = columns.get(c, 0) + 1
    report = {"scenarios": len(results), "samples": written, "matched": matched,
              "match_rate": matched / written if written else float("nan"),
              "mismatched_samples_by_metric_column": columns, "errors": len(errors),
              "missing_iterations": sum(len(r.get("missing", [])) for r in results),
              "seconds": time.time() - start, "per_scenario": results}
    (out / "_report.json").write_text(json.dumps(report, indent=1))
    print(f"[step-sidecar] done: {written} samples, {matched} match ({report['match_rate']:.4f}), "
          f"mismatches by metric column {columns}, {len(errors)} scenarios failed; report in {out / '_report.json'}")
    for r in errors[:5]:
        print(f"  {r['scenario']}: {r['error'].splitlines()[-1]}")


if __name__ == "__main__":
    main()
