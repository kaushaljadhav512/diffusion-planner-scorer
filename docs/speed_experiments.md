# Speed experiments: method and reproduction

Direction 1 of [future_directions.md](future_directions.md): make `ps_safety`'s selection cheaper without changing its
picks. This page covers how each experiment works, how it was checked and how to rerun it. The results tables are in
[run_status.md](run_status.md), "Speed experiments 1–4". Updated 2026-11-30.

**Retained: 1 + 2(a) + 4, with CPU route progress.** 2(b) and 3 were measured and their code removed.

## How to enable them

| Experiment | Where | Default |
| --- | --- | --- |
| 1. Encoding reuse | `VerifierSelector(reuse_encoding=True)`; `sample_candidates(..., return_encoding=True)` passes the encoding through `SelectionContext.encoding` | on |
| 2(a). Lane pruning | `VerifierSelector(prune_lanes=True)`, which sets `Verifier.prune_lanes`; `step_lane_features(..., prune=True)` | on in simulation |
| 4. CUDA graph replay | `VerifierSelector(cuda_graph=True)`: the planner calls `selector.prepare` on a scenario's first step, outside the timing, which captures the graph and sets `model.timestep_runner` | on in simulation |

In simulation `scripts/run_sim.sh` turns on 2(a) and 4 for the learned selectors (`VERIFIER_FAST=1`, the default);
`VERIFIER_FAST=0` runs the plain path and tags the run `_slow`. The constructor defaults stay off, so the benchmarks
and tests choose explicitly. Closed-loop timing and the same-picks check are in [run_status.md](run_status.md),
"Speed: `ps_safety` with fast inference".

Encoding reuse checks once per scenario, in `planner.initialize`, that the sampler's and the verifier's encoders have
identical weights and buffers and are both in eval mode. On a mismatch it warns and the verifier runs its own encoder.

## Conditions

RTX 4090, PyTorch `2.0.0+cu118`, batch 1, sampling seed 0, 50 sorted cached scenes (`cache/test_diversity`) and 10
excluded warmups per checkpoint and K, the three `ps_safety` checkpoints (training seeds 0–2). 1 runs at K = 16, the
others at K = 16 and 64. Each experiment compares its two paths on the same candidates in one session, alternating
call order, so its baseline is the previously retained configuration (see the table in run_status). Summaries are
means over checkpoints of each checkpoint's median; they are not pooled medians or means of paired savings. These are
cached-scene selection timings, not whole-planner latency or closed-loop scores.

## 1. Reuse the sampler's scene encoding

The verifier used to run DP's scene encoder a second time. `sample_candidates` now returns the encoding it already
computed, and the selector passes it to `Verifier.forward(encoding=...)`. Both paths use CPU route progress, with
pruning and graph replay off. Checked: all 150 picks match and the largest logit difference is 0.

## 2(a). Prune lanes near the plans

Only the geometric lane-feature calculation is pruned; the scene encoder still sees every lane. A lane is kept if it
can affect containment, an unsaturated distance or the selected lane's attributes for some corner of some candidate,
so the features are preserved exactly rather than approximated by a radius cut-off. Lane order and tie handling are
kept. Bounds, variable-size packing and synchronization are inside the timings. With B > 1 scenes are processed one
at a time. Scalar features only (`step_lane="scalars"`).

Checked: all 300 comparisons have identical features, logits and picks. The 300 comparisons cover only 50 distinct
scenes; before relying on it in a large evaluation, compare dense and pruned features on successive closed-loop steps,
including off-route states and overlapping lanes.

## 2(b). Compile the pruned lane geometry (removed)

`torch.compile(fullgraph=True, dynamic=True)` with Inductor on the packed scalar geometry; bounds and packing stayed
eager. It stopped in the first warmup (`PSSafety0`, K = 16, scene `sg-one-north_1b3f926851c35f8f`): features agreed to
8.0e-7, but one of 112 logits (candidate 4's progress logit) differed by 7.4e-5, outside `atol = rtol = 1e-5`. The
pick matched and the selector replaces that logit with CPU progress, but the acceptance check was not relaxed. The
first compiled call took 52 s, 6.8 s of it in Inductor. The benchmark `scripts/bench_lane_compile.py` and the code
were removed; the failure record is `results/runtime_lane_compile_probe_compiler.json`.

## 3. Route progress on the GPU (removed)

A batched torch version of the NumPy `route_progress`, keeping route chaining, ties, cycle prevention, zero-point
filtering, gap segments, clipping and the empty-route fallback (float32 geometry, float64 endpoint projections).
Checked: all 300 progress, ratio and score comparisons within `atol = rtol = 1e-5`, gates and picks identical,
progress bitwise equal in 192 of 300 (largest error 0.07 mm). It was slower at K = 16 and only marginally faster at
K = 64, so the GPU module, its selector option, benchmark (`scripts/bench_route_progress.py`) and tests were removed.

## 4. CUDA graph replay of the timestep network

`diffusion_planner/scorer/cuda_graph_verifier.py` warms up and captures one graph per checkpoint and input
signature: the kinematic and lane projections, decoder and heads. Scene and route encoding, lane geometry (including
pruning), CPU route progress and the final pick stay eager, because the route encoder filters rows and pruning packs
a variable number of lanes. Each replay copies fresh inputs in and clones the outputs, so a later replay cannot
overwrite earlier results; the copies are inside the timings. `model.py` moved fixed tensors (current pose, metric
indices) into non-checkpoint buffers and gives repeat sizes explicitly so capture needs no host sync; weights and
checkpoint keys are unchanged, and the eager path shares the refactor.

Constraints: batch 1, eval mode, no gradients or autocast, a fixed input signature (shape, stride, dtype, device,
including K), single-threaded use. A new signature needs a new prepared runner; nothing is captured inside a timed
call. Moving or recasting the model after `prepare` needs a new runner too: the graph keeps the old parameter
addresses and is not checked against them. Preparation (three warmups and capture) is a one-off startup cost per
checkpoint and K.

Checked: all 300 comparisons have bitwise-identical logits and auxiliary outputs and identical picks, for both the
isolated network and the full verifier forward.

## Reproduce

On the benchmark machine:

```bash
conda activate diffusion_planner
source setup/config.env
CKPTS="PSSafety0=results/verifier/ps_safety/best.pt PSSafety1=results/verifier/ps_safety/seed1/best.pt PSSafety2=results/verifier/ps_safety/seed2/best.pt"
COMMON="--cache_dir $NUPLAN_HOME/cache/test_diversity --num_scenes 50 --warmup 10 --seed 0"

# 1. Encoding reuse
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/bench_selectors.py --ckpts $CKPTS \
  --ep-cv PSSafety0 PSSafety1 PSSafety2 --device cuda --K 16 $COMMON \
  --out results/runtime_encoding_reuse_ps_safety_k16_repeat1.csv

# 2(a). Lane pruning
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/bench_lane_pruning.py --ckpts $CKPTS \
  --device cuda --K 16 64 $COMMON --out results/runtime_lane_pruning.csv

# 4. CUDA graph replay
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/bench_cuda_graph.py --ckpts $CKPTS \
  --K 16 64 --graph_warmup 3 $COMMON --out results/runtime_cuda_graph.csv
```

Each writes a summary CSV, plus a per-scene `_scenes.csv` (2(a), 4) and a `_preparation.csv` and status JSON (4). The 3
result files (`results/runtime_route_progress*`) are kept, but its benchmark no longer exists. An earlier S1-EP round
of the same experiments is superseded by these `ps_safety` runs; its numbers are in the history of branch
`speed-experiments`.

Tests: `tests/test_verifier.py` (encoding reuse and its fallback), `tests/test_lane_features.py` (pruned vs dense
features), `tests/test_cuda_graph_verifier.py` (replay after changed inputs, kept outputs, rejected signatures),
`tests/test_sampling.py`, `tests/test_planner_report.py`.
