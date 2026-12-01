# Speed experiments: ps_safety

Updated 2026-11-30. Completed ps_safety evaluations for experiments 1, 2(a), 2(b), 3 and 4.

## Experiment status

**Retain 1 + 2(a) + 4 with CPU route progress.** Graph replay remains opt-in and requires preparation for each checkpoint/input signature.

| Experiment | ps_safety rerun status |
| --- | --- |
| 1. Reuse the sampler's scene encoding | **Complete — retain.** Latest retained run: 32.07% lower selection latency at K = 16; lower p90 for every checkpoint; 150/150 matching picks and zero logit difference. |
| 2(a). Prune lanes near the plans | **Complete — retain.** Selection latency 2.68% lower at K = 16 and 60.59% lower at K = 64; all 300 feature/logit/pick comparisons pass. |
| 2(b). Compile lane-feature operations | **Failed correctness — implementation removed.** First seed-0/K = 16 warmup fails the all-logit tolerance check; features pass and pick matches. No accepted timing result; failure records retained. |
| 3. Compute route progress on the GPU | **Complete — GPU implementation removed; CPU retained.** All 300 correctness checks pass; GPU selection is 2.32% slower at K = 16 and 2.37% faster at K = 64. The modest K = 64 benefit was not sufficient to retain the implementation. Results are preserved. |
| 4. CUDA graph replay | **Complete — retain with 1 + 2(a).** Additional selection-latency reduction of 14.05% at K = 16 and 3.35% at K = 64; all 300 pairs faster with identical logits, auxiliary outputs and picks. Graph preparation is required. |

## Conditions and interpretation

The runs use an RTX 4090, PyTorch `2.0.0+cu118`, batch size 1, sampling seed 0, 50 sorted cached scenes and 10 excluded warmups per checkpoint/K group. Training seeds 0–2 identify the three checkpoints, independently of the sampling seed. Experiments 2(a), 3 and 4 evaluate K = 16 and 64; Experiment 1 evaluates K = 16. Experiment 2(b) stopped in the first K = 16 warmup.

Each experiment compares its two paths on the same candidates. The 300 comparisons in a full two-K experiment reuse 50 distinct scenes. These are cached-scene selection timings, not total planner latency or closed-loop driving scores. Each experiment is one timing session. Do not add or multiply gains from separate sessions into a claimed combined speedup.

Summary medians/p90s for 2(a), 3 and 4 were recalculated from the per-scene CSVs; all agree. The per-scene keys are unique and timings are finite. Timing sources and hashes are listed below.

## Experiment 1: reuse the sampler's scene encoding

This section contains only the latest retained original-settings run, `runtime_encoding_reuse_ps_safety_k16_repeat1.csv`. The baseline recomputes the scene encoding; reuse passes the sampler's encoding to the verifier after exact encoder compatibility checks. Both paths use computed CPU route progress. Lane pruning and graph replay are disabled.

All 150 picks match and the maximum logit difference is zero. Mean checkpoint-median selection latency falls from **6.2556 to 4.2493 ms**, saving **2.0062 ms**, a **32.07% reduction** and **1.4721× speedup**.

### Selection latency

Source: [runtime_encoding_reuse_ps_safety_k16_repeat1.csv](../results/runtime_encoding_reuse_ps_safety_k16_repeat1.csv).

| K | Checkpoint | Baseline median (ms) | Candidate median (ms) | Saved (ms) | Latency reduction | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 6.3281 | 4.2592 | 2.0689 | 32.69% | 1.4857× |
| 16 | PSSafety1 | 6.2267 | 4.2502 | 1.9764 | 31.74% | 1.4650× |
| 16 | PSSafety2 | 6.2120 | 4.2386 | 1.9734 | 31.77% | 1.4656× |
| 16 | **Mean of checkpoint medians** | **6.2556** | **4.2493** | **2.0062** | **32.07%** | **1.4721×** |

Summary rows average checkpoint medians first, then calculate saved time, percentage reduction and speedup. They are not pooled medians or means of paired savings. Negative savings/reductions mean the candidate path is slower.

### P90 selection latency

| K | Checkpoint | Baseline p90 (ms) | Candidate p90 (ms) | Latency reduction |
| --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 6.6150 | 4.6080 | 30.34% |
| 16 | PSSafety1 | 6.6147 | 4.6228 | 30.11% |
| 16 | PSSafety2 | 6.5917 | 4.6374 | 29.65% |

P90 improves for all three checkpoints by 29.65–30.34%. Correctness checks also run during warmup, outside the reported counts.

### Component medians

| Checkpoint | Sampling (ms) | Verifier, own encoder (ms) | Verifier, reuse (ms) | Lane features (ms) | CPU progress (ms) |
| --- | --- | --- | --- | --- | --- |
| PSSafety0 | 22.9050 | 5.3245 | 3.3816 | 2.3705 | 0.7133 |
| PSSafety1 | 22.8116 | 5.3133 | 3.3836 | 2.3719 | 0.7107 |
| PSSafety2 | 22.7636 | 5.3087 | 3.3800 | 2.3702 | 0.7120 |

### Recorded command

```bash
cd /home/teamj/neha/diffusion-planner-scorer
conda activate diffusion_planner
export NUPLAN_HOME="$HOME/neha/nuplan"
source setup/config.env
set -o pipefail
nvidia-smi

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u scripts/bench_selectors.py \
  --ckpts \
    PSSafety0=results/verifier/ps_safety/best.pt \
    PSSafety1=results/verifier/ps_safety/seed1/best.pt \
    PSSafety2=results/verifier/ps_safety/seed2/best.pt \
  --cache_dir "$NUPLAN_HOME/cache/test_diversity" \
  --ep-cv PSSafety0 PSSafety1 PSSafety2 \
  --device cuda --K 16 --num_scenes 50 --warmup 10 --seed 0 \
  --out results/runtime_encoding_reuse_ps_safety_k16_repeat1.csv \
  2>&1 | tee results/runtime_encoding_reuse_ps_safety_k16_repeat1.log
```

## Experiment 2(a): conservative eager lane pruning

Both paths reuse the sampler's encoding and compute CPU route progress. The baseline scores all lanes; pruning keeps a conservative set of lanes and preserves lane ordering and tie handling. Bounds, variable-size packing and synchronization are included in pruning timings. Compilation and CUDA graphs are disabled.

All **300 comparisons have matching features, logits and picks**, with zero maximum feature/logit error. Mean checkpoint-median selection latency is **4.3083 → 4.1928 ms at K = 16** (2.68% lower, 1.0276×) and **12.0663 → 4.7548 ms at K = 64** (60.59% lower, 2.5377×).

### Selection latency

Source: [runtime_lane_pruning.csv](../results/runtime_lane_pruning.csv).

| K | Checkpoint | Baseline median (ms) | Candidate median (ms) | Saved (ms) | Latency reduction | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 4.3571 | 4.2884 | 0.0688 | 1.58% | 1.0160× |
| 16 | PSSafety1 | 4.3010 | 4.1567 | 0.1442 | 3.35% | 1.0347× |
| 16 | PSSafety2 | 4.2668 | 4.1332 | 0.1336 | 3.13% | 1.0323× |
| 16 | **Mean of checkpoint medians** | **4.3083** | **4.1928** | **0.1155** | **2.68%** | **1.0276×** |
| 64 | PSSafety0 | 12.0593 | 4.7130 | 7.3463 | 60.92% | 2.5587× |
| 64 | PSSafety1 | 12.0601 | 4.7793 | 7.2808 | 60.37% | 2.5234× |
| 64 | PSSafety2 | 12.0795 | 4.7723 | 7.3073 | 60.49% | 2.5312× |
| 64 | **Mean of checkpoint medians** | **12.0663** | **4.7548** | **7.3115** | **60.59%** | **2.5377×** |

Summary rows average checkpoint medians first, then calculate saved time, percentage reduction and speedup. They are not pooled medians or means of paired savings. Negative savings/reductions mean the candidate path is slower.

### P90 selection latency

| K | Checkpoint | Baseline p90 (ms) | Candidate p90 (ms) | Latency reduction |
| --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 4.6461 | 4.5219 | 2.67% |
| 16 | PSSafety1 | 4.6511 | 4.5232 | 2.75% |
| 16 | PSSafety2 | 4.6362 | 4.5246 | 2.41% |
| 64 | PSSafety0 | 12.4457 | 5.7183 | 54.05% |
| 64 | PSSafety1 | 12.5108 | 5.8124 | 53.54% |
| 64 | PSSafety2 | 12.4947 | 5.7733 | 53.79% |

### Paired selection timings

Source: [runtime_lane_pruning_scenes.csv](../results/runtime_lane_pruning_scenes.csv).

| K | Candidate faster | Candidate slower | Mean paired saving (ms) | Median paired saving (ms) | Minimum paired saving (ms) |
| --- | --- | --- | --- | --- | --- |
| 16 | 140/150 | 10/150 | 0.1241 | 0.1421 | -0.2131 |
| 64 | 150/150 | 0/150 | 7.2086 | 7.3972 | 5.2558 |

### Isolated lane-feature cost

| K | Baseline (ms) | Candidate (ms) | Latency reduction | Speedup |
| --- | --- | --- | --- | --- |
| 16 | 2.3565 | 1.8243 | 22.59% | 1.2918× |
| 64 | 9.5020 | 2.1601 | 77.27% | 4.3988× |

Component values are means of checkpoint medians. These costs are already inside selection; separately measured component medians do not sum to an exact selection-time breakdown.

Pruning improves every group’s p90 and wins 140/150 pairs at K = 16 and 150/150 at K = 64. Retain it as an optional optimization and the baseline for subsequent experiments. The K = 16 gain is modest and needs repetition before assuming it is stable in deployment; the K = 64 gain is large. The difference between isolated lane savings and full-selection savings was not profiled.

### Recorded command

```bash
cd /home/teamj/neha/diffusion-planner-scorer
conda activate diffusion_planner
export NUPLAN_HOME="$HOME/neha/nuplan"
source setup/config.env
set -o pipefail
nvidia-smi

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u scripts/bench_lane_pruning.py \
  --ckpts \
    PSSafety0=results/verifier/ps_safety/best.pt \
    PSSafety1=results/verifier/ps_safety/seed1/best.pt \
    PSSafety2=results/verifier/ps_safety/seed2/best.pt \
  --cache_dir "$NUPLAN_HOME/cache/test_diversity" \
  --device cuda --K 16 64 --num_scenes 50 --warmup 10 --seed 0 \
  --out results/runtime_lane_pruning.csv \
  2>&1 | tee results/runtime_lane_pruning.log
```

## Experiment 2(b): compile the pruned scalar geometry

**Failed the all-logit equivalence check; implementation, benchmark, dedicated tests and dispatch hooks removed.** The failure record is retained. Both paths used encoding reuse, eager pruning and CPU progress. The experimental path compiled packed scalar geometry with `torch.compile(fullgraph=True, dynamic=True)` and Inductor; bounds and variable-length packing stayed eager.

The run requested three checkpoints, K = 16/64, 50 measured scenes and 10 warmups. It stopped at `PSSafety0 K=16 iteration=0`, scene `sg-one-north_1b3f926851c35f8f`: the first warmup. No measured scene, later checkpoint or K = 64 comparison was reached.

Source: [runtime_lane_compile_probe_compiler.json](../results/runtime_lane_compile_probe_compiler.json).

| Check | Result |
| --- | --- |
| Maximum absolute feature difference | `8.046627044677734e-07` |
| Feature tolerance (`atol=rtol=1e-5`) | Passed; not bitwise equal |
| Exact feature columns 4, 5, 9, 10, 11 | Passed: lane count, route membership, selected speed/has-speed/red-light |
| Pick | Matched on the checked warmup |
| Maximum absolute logit difference | `7.390975952148438e-05` |
| All-logit tolerance | Failed: 1/112 values, index `(0, 4, 3)` |
| Relative difference at failing value | `1.2893050895110456e-5` |
| Repeated eager logit difference | `0.0` |
| Measured comparisons / completed groups | 0 / 0 |
| Compiled graphs | 1 |
| First compiled selection, including preparation | 52.2474 s |
| Inductor backend compilation | 6.7773 s |

The tolerance combines absolute and relative terms: `abs(actual - reference) <= atol + rtol * abs(reference)`. The failed value exceeded the combined bound. The feature differences and exactly matching eager repeat are consistent with compiled geometry roundoff propagating through the verifier; the individual operation responsible was not isolated.

The failed entry is candidate 4's **progress logit**. This selector replaces that metric with CPU-computed progress before forming the final score. The other 111 logits passed tolerance and the pick matched, so this establishes an all-logit equivalence failure, with no observed selection change on the single checked case. Equivalence across the requested dataset remains unestablished. The acceptance criterion was not relaxed.

Preparation includes more than the backend compiler call. The uninstrumented remainder is not attributed to a specific cause; neither preparation measure is steady-state selection latency. Summary and per-scene CSVs are header-only. The removed benchmark was `scripts/bench_lane_compile.py`, using the same checkpoint/cache/K/scenes/warmup/seed options as the other runs and output stem `results/runtime_lane_compile_probe`. Reproduction would require restoring its implementation.

## Experiment 3: GPU route progress

**Correctness passed; GPU implementation removed after evaluation. CPU route progress is retained.** The GPU module, selector backend option, benchmark and dedicated tests have been removed. The summary, per-scene results, status JSON and console log are preserved. Experiments 1, 2(a) and 4 remain implemented.

During this run, both paths kept 1 + 2(a) enabled, with lane compilation and graph replay disabled. The tensor implementation was reconstructed from the retained NumPy reference and recorded method, not recovered verbatim from the earlier S1-EP implementation. The method and results below describe that removed implementation.

Route chaining, ties, cycle prevention, zero-point filtering, gap segments, clipping and empty-route fallback are preserved. Geometry/cumulative lengths use float32; endpoint projections use float64 before conversion to the selector’s float32 values. Each path’s transfers and route construction are included. Eager chaining still synchronizes scalar indices with the host.

All **300 progress, ratio and final-score tolerance checks pass**, and all gates and picks match exactly. Progress is bitwise equal in **192/300 comparisons** (32/50 per group). Maximum absolute errors are **6.866455078125e-5 m** in progress (about 0.069 mm), **1.3113021850585938e-6** in normalized ratio and **4.172325134277344e-7** in final score. The tolerance is `atol=rtol=1e-5`.

### Selection latency

Baseline is CPU/NumPy; candidate is GPU/PyTorch.

Source: [runtime_route_progress.csv](../results/runtime_route_progress.csv).

| K | Checkpoint | Baseline median (ms) | Candidate median (ms) | Saved (ms) | Latency reduction | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 4.1366 | 4.2283 | -0.0917 | -2.22% | 0.9783× |
| 16 | PSSafety1 | 4.8541 | 4.9213 | -0.0672 | -1.38% | 0.9864× |
| 16 | PSSafety2 | 5.1043 | 5.2724 | -0.1681 | -3.29% | 0.9681× |
| 16 | **Mean of checkpoint medians** | **4.6983** | **4.8073** | **-0.1090** | **-2.32%** | **0.9773×** |
| 64 | PSSafety0 | 5.1747 | 5.1685 | 0.0062 | 0.12% | 1.0012× |
| 64 | PSSafety1 | 4.6248 | 4.4493 | 0.1755 | 3.80% | 1.0395× |
| 64 | PSSafety2 | 4.7025 | 4.5401 | 0.1624 | 3.45% | 1.0358× |
| 64 | **Mean of checkpoint medians** | **4.8340** | **4.7193** | **0.1147** | **2.37%** | **1.0243×** |

Summary rows average checkpoint medians first, then calculate saved time, percentage reduction and speedup. They are not pooled medians or means of paired savings. Negative savings/reductions mean the candidate path is slower.

### P90 selection latency

| K | Checkpoint | Baseline p90 (ms) | Candidate p90 (ms) | Latency reduction |
| --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 4.4870 | 4.3926 | 2.10% |
| 16 | PSSafety1 | 5.7105 | 5.5333 | 3.10% |
| 16 | PSSafety2 | 5.6443 | 5.6723 | -0.50% |
| 64 | PSSafety0 | 6.2762 | 5.9737 | 4.82% |
| 64 | PSSafety1 | 5.6526 | 5.4627 | 3.36% |
| 64 | PSSafety2 | 5.6865 | 5.5046 | 3.20% |

### Paired selection timings

Source: [runtime_route_progress_scenes.csv](../results/runtime_route_progress_scenes.csv).

| K | Candidate faster | Candidate slower | Mean paired saving (ms) | Median paired saving (ms) | Minimum paired saving (ms) |
| --- | --- | --- | --- | --- | --- |
| 16 | 53/150 | 97/150 | -0.1145 | -0.1409 | -4.3871 |
| 64 | 93/150 | 57/150 | 0.0170 | 0.0596 | -7.5076 |

K = 16 gets slower in 97/150 pairs. At K = 64, the GPU wins 93/150 pairs and improves every checkpoint’s p90, but the mean paired saving is only **0.0170 ms**. Seed 0 at K = 64 has a **0.1039 ms mean paired slowdown**, despite a 0.0062 ms improvement between separate medians. Both statistics include every measured pair.

### Isolated progress cost

| K | Baseline (ms) | Candidate (ms) | Latency reduction | Speedup |
| --- | --- | --- | --- | --- |
| 16 | 0.7800 | 0.9788 | -25.48% | 0.7970× |
| 64 | 0.8880 | 0.9043 | -1.84% | 0.9819× |

Component values are means of checkpoint medians. These costs are already inside selection; separately measured component medians do not sum to an exact selection-time breakdown.

The isolated GPU progress component is slower in median in every group. This run does not isolate why full selection nevertheless improves modestly at K = 64. Small GPU operations and host synchronization are plausible costs, but their contributions were not profiled.

Call order was balanced at 25 scenes per order in every group. At K = 64, GPU selection won 39/75 pairs when CPU selection ran first and 54/75 when GPU selection ran first. Those groups contain different scenes, so this is not an isolated order-effect estimate. A repeat with swapped per-scene call order and rotated checkpoint order would help assess stability. Checkpoint groups ran sequentially and baseline latency varies substantially; hardware/load or training-seed causes were not isolated.

**Retain CPU route progress and remove the GPU path.** The K = 16 slowdown and modest, unconfirmed K = 64 benefit do not justify retaining this implementation. Any future GPU-progress investigation would require a new or restored implementation and fresh validation.

### Historical command

This records the completed run. `scripts/bench_route_progress.py` has since been removed; the command is no longer runnable without restoring Experiment 3.

```bash
cd /home/teamj/neha/diffusion-planner-scorer
conda activate diffusion_planner
export NUPLAN_HOME="$HOME/neha/nuplan"
source setup/config.env
set -o pipefail
nvidia-smi

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u scripts/bench_route_progress.py \
  --ckpts \
    PSSafety0=results/verifier/ps_safety/best.pt \
    PSSafety1=results/verifier/ps_safety/seed1/best.pt \
    PSSafety2=results/verifier/ps_safety/seed2/best.pt \
  --cache_dir "$NUPLAN_HOME/cache/test_diversity" \
  --device cuda --K 16 64 --num_scenes 50 --warmup 10 --seed 0 \
  --out results/runtime_route_progress.csv \
  2>&1 | tee results/runtime_route_progress.log
```

## Experiment 4: CUDA graph replay

**Retain 4 alongside 1 + 2(a), with CPU route progress.** Both paths use encoding reuse and eager lane pruning. Only the experimental path replays the timestep network: kinematic/lane projections, decoder and heads. Scene/route encoding, lane geometry and CPU progress remain eager. There is no lane compilation or precision change.

All **300 comparisons have bitwise-identical logits and auxiliary outputs**, zero maximum errors and matching picks. Both isolated network and full verifier forward paths are checked at `atol=rtol=1e-5`; picks must match exactly. All warmups are checked as well.

### Selection latency

Source: [runtime_cuda_graph.csv](../results/runtime_cuda_graph.csv).

| K | Checkpoint | Baseline median (ms) | Candidate median (ms) | Saved (ms) | Latency reduction | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 4.2738 | 3.6499 | 0.6239 | 14.60% | 1.1709× |
| 16 | PSSafety1 | 4.1606 | 3.5906 | 0.5700 | 13.70% | 1.1588× |
| 16 | PSSafety2 | 4.1051 | 3.5368 | 0.5682 | 13.84% | 1.1607× |
| 16 | **Mean of checkpoint medians** | **4.1798** | **3.5924** | **0.5874** | **14.05%** | **1.1635×** |
| 64 | PSSafety0 | 4.6140 | 4.4824 | 0.1316 | 2.85% | 1.0294× |
| 64 | PSSafety1 | 4.7257 | 4.5508 | 0.1749 | 3.70% | 1.0384× |
| 64 | PSSafety2 | 4.7216 | 4.5577 | 0.1639 | 3.47% | 1.0360× |
| 64 | **Mean of checkpoint medians** | **4.6871** | **4.5303** | **0.1568** | **3.35%** | **1.0346×** |

Summary rows average checkpoint medians first, then calculate saved time, percentage reduction and speedup. They are not pooled medians or means of paired savings. Negative savings/reductions mean the candidate path is slower.

### P90 selection latency

| K | Checkpoint | Baseline p90 (ms) | Candidate p90 (ms) | Latency reduction |
| --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 4.5462 | 3.9554 | 12.99% |
| 16 | PSSafety1 | 4.5309 | 3.9389 | 13.07% |
| 16 | PSSafety2 | 4.4986 | 3.9101 | 13.08% |
| 64 | PSSafety0 | 5.6609 | 5.5776 | 1.47% |
| 64 | PSSafety1 | 5.8269 | 5.6370 | 3.26% |
| 64 | PSSafety2 | 5.8373 | 5.6327 | 3.50% |

P90 is lower in every group: 12.99–13.08% at K = 16 and 1.47–3.50% at K = 64.

### Paired selection timings

Source: [runtime_cuda_graph_scenes.csv](../results/runtime_cuda_graph_scenes.csv).

| K | Candidate faster | Candidate slower | Mean paired saving (ms) | Median paired saving (ms) | Minimum paired saving (ms) |
| --- | --- | --- | --- | --- | --- |
| 16 | 150/150 | 0/150 | 0.5768 | 0.5685 | 0.4537 |
| 64 | 150/150 | 0/150 | 0.1481 | 0.1445 | 0.0088 |

Graph replay is faster in every one of the 300 measured pairs. The K = 16 saving is larger; the smaller K = 64 saving also holds in every measured pair.

### Isolated network cost

| K | Baseline (ms) | Candidate (ms) | Latency reduction | Speedup |
| --- | --- | --- | --- | --- |
| 16 | 1.0003 | 0.4377 | 56.24% | 2.2851× |
| 64 | 1.0147 | 0.8189 | 19.29% | 1.2391× |

Component values are means of checkpoint medians. These costs are already inside selection; separately measured component medians do not sum to an exact selection-time breakdown.

Replay input and output copies are included. Network timing excludes scene/route encoding, lane geometry, CPU progress and final selection; full selection timing includes those costs. Individual kernel/launch contributions were not profiled.

### Preparation and graph reuse

Source: [runtime_cuda_graph_preparation.csv](../results/runtime_cuda_graph_preparation.csv).

| K | Checkpoint | Preparation (ms) | Allocated-memory delta (MiB) | Estimated selections to repay preparation |
| --- | --- | --- | --- | --- |
| 16 | PSSafety0 | 46.7422 | 8.46 | 80 |
| 16 | PSSafety1 | 43.7120 | 8.46 | 77 |
| 16 | PSSafety2 | 44.3844 | 8.46 | 79 |
| 64 | PSSafety0 | 46.7656 | 9.26 | 322 |
| 64 | PSSafety1 | 62.9945 | 9.26 | 434 |
| 64 | PSSafety2 | 62.6438 | 9.26 | 409 |

Preparation includes three graph warmups, allocation and capture, once per checkpoint/K. The estimate is `ceil(preparation_ms / mean_paired_selection_saving_ms)`. It extrapolates the observed saving to repeated selections using the same graph, and is not an observed break-even measurement. The estimates exceed the 50 measured selections per group: the benchmark establishes a steady-state gain, not a net saving for its short run including preparation.

Allocated-memory delta is the change in PyTorch allocated bytes during preparation, not total or peak GPU memory. The runner requires B = 1, eval mode, gradients and autocast disabled, and a fixed input signature (shape, stride, dtype and device, including K). A changed signature requires a new runner and preparation outside timed inference. Each runner owns its buffers and is intended for single-threaded use.

Graph replay remains opt-in with explicit preparation. No planner defaults were changed while documenting this run. Correctness covers these cached inputs; repeat-session uncertainty and closed-loop performance were not measured.

### Recorded command

```bash
cd /home/teamj/neha/diffusion-planner-scorer
conda activate diffusion_planner
export NUPLAN_HOME="$HOME/neha/nuplan"
source setup/config.env
set -o pipefail
nvidia-smi

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u scripts/bench_cuda_graph.py \
  --ckpts \
    PSSafety0=results/verifier/ps_safety/best.pt \
    PSSafety1=results/verifier/ps_safety/seed1/best.pt \
    PSSafety2=results/verifier/ps_safety/seed2/best.pt \
  --cache_dir "$NUPLAN_HOME/cache/test_diversity" \
  --K 16 64 --num_scenes 50 --warmup 10 --graph_warmup 3 --seed 0 \
  --out results/runtime_cuda_graph.csv \
  2>&1 | tee results/runtime_cuda_graph.log
```

## Result files and implementation

The result paths for experiments 2(a), 2(b), 3 and 4 now contain the ps_safety reruns, replacing the earlier S1-EP files. The S1-EP document is historical. Experiment 1 uses only `runtime_encoding_reuse_ps_safety_k16_repeat1.csv` and its log.

Implementation and checks:

- [Encoding-reuse benchmark](../scripts/bench_selectors.py), [sampler](../diffusion_planner/scorer/sampling.py) and [selectors](../diffusion_planner/scorer/selectors.py).
- [Lane-pruning benchmark](../scripts/bench_lane_pruning.py) and [lane features](../diffusion_planner/scorer/lane_features.py).
- Retained [CPU route progress](../diffusion_planner/scorer/route_progress.py) and [CPU progress tests](../tests/test_route_progress.py). Experiment 3's GPU module, benchmark, selector backend option and dedicated tests were removed after evaluation; its result files remain below.
- [CUDA graph benchmark](../scripts/bench_cuda_graph.py), [runner](../diffusion_planner/scorer/cuda_graph_verifier.py) and [tests](../tests/test_cuda_graph_verifier.py).
- [Verifier](../diffusion_planner/scorer/model.py) and [metric ordering](../diffusion_planner/scorer/metrics.py) establish how the failing 2(b) progress logit is calculated and replaced by the selector.

## Sources and SHA-256 hashes

- [runtime_encoding_reuse_ps_safety_k16_repeat1.csv](../results/runtime_encoding_reuse_ps_safety_k16_repeat1.csv): `82bcead44dcc9871067f3acc31769e08eae2bbc31e929bc0b2cb8a66eefac52e`

- [runtime_encoding_reuse_ps_safety_k16_repeat1.log](../results/runtime_encoding_reuse_ps_safety_k16_repeat1.log): `a5b8b884a38e30b04febe36254e02f8b3dcde0dd4fc6a30eecba62c832e86621`

- [runtime_lane_pruning.csv](../results/runtime_lane_pruning.csv): `653c7c608a3399038dbf113a49c6d7bb56bddd93a53f3720ac48a2dc5e5fdfdb`

- [runtime_lane_pruning_scenes.csv](../results/runtime_lane_pruning_scenes.csv): `095938e687bdd431476394edf6000afa98cc6ed721c2b11c251807cc3744df08`

- [runtime_lane_pruning.log](../results/runtime_lane_pruning.log): `762188145b70719426cce0ac2bebcf2086127d8eaff8e55a4958dbb38d370828`

- [runtime_lane_compile_probe_compiler.json](../results/runtime_lane_compile_probe_compiler.json): `80d8a115ed75ca6b8c8330c7f791bbcc9620c47ba276042c855145fa04348fa5`

- [runtime_lane_compile_probe_preparation.csv](../results/runtime_lane_compile_probe_preparation.csv): `5e3e6d70c3a34a2886ff3d704aff863e61de52dc5d089ea0fcd36468798c2650`

- [runtime_lane_compile_probe.csv](../results/runtime_lane_compile_probe.csv): `6a4c5017778b1e719b9cd8fcf9d05bd050614e272a68f64ba0c35313e94bbc75`

- [runtime_lane_compile_probe_scenes.csv](../results/runtime_lane_compile_probe_scenes.csv): `1371a2b6c20523dbf82ffbc563378e40f0b011a15b8a29bb5bbf114ad51dea08`

- [runtime_lane_compile_probe.log](../results/runtime_lane_compile_probe.log): `466ab9bffdd204b0999e73fcc8b7a09e0abea1d74ad1e642dd79212bf69216f3`

- [runtime_route_progress.csv](../results/runtime_route_progress.csv): `d9bbd7c49488d813763610cb1b1d45cf3cbc8186c187b4988d6af576c9b5ab06`

- [runtime_route_progress_scenes.csv](../results/runtime_route_progress_scenes.csv): `062121fe9465aa04d99f57941e590d2f2e522b6c86ea18738faf52e785d2a851`

- [runtime_route_progress_status.json](../results/runtime_route_progress_status.json): `0a478429f771c9a9559a2660a660339f290926ab95a0e9038b13184d525b27d0`

- [runtime_route_progress.log](../results/runtime_route_progress.log): `8575f274beb5e2370af5a8ecaf15129cff1a791a14eb077040fd66c7a1a73ba1`

- [runtime_cuda_graph.csv](../results/runtime_cuda_graph.csv): `5a084a2b563d4f490956b0e3cc23ff55ddd514da8159868ec58c9d947de5d02b`

- [runtime_cuda_graph_scenes.csv](../results/runtime_cuda_graph_scenes.csv): `1aa8a84cb09f7b95223430634bf0880c5fa5febb68429ffed23148209a608f13`

- [runtime_cuda_graph_preparation.csv](../results/runtime_cuda_graph_preparation.csv): `df07d9ebcb51d5ab545455261b696460b1cd6a829e3c10017a93ecad3c458201`

- [runtime_cuda_graph_status.json](../results/runtime_cuda_graph_status.json): `2f46babf6b285b757e175dac0ecc06d58d08a0cf07fd56d0d11bfea753223bd8`

- [runtime_cuda_graph.log](../results/runtime_cuda_graph.log): `de10c59f9e6b3b7a8904f0abee2e781ac82a80b5684493fc87a3764c0491a138`
