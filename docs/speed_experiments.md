# Speed experiment results

Updated 2026-11-30. This is the results log for the **Speed experiments** section of
[future_directions.md](future_directions.md#speed-experiments), separate from that document's other research directions.

Experiment 1 passes its cached-scene correctness and timing checks at K = 16. Reusing the sampler's scene encoding
reduces S1-EP selection latency from **6.7851 to 4.7573 ms**, a **2.0279 ms (29.89%) reduction**, or **1.4263× speedup**,
using the arithmetic mean of the three checkpoints' median latencies. All **150 measured selections** match the
baseline, with **zero maximum absolute logit difference**. These are selection timings on an RTX 4090, not whole-planner
runtime or a new closed-loop driving-score result. [1]

Experiment 2(a) also passes. On top of encoding reuse, conservative lane pruning reduces selection latency from
**4.7695 to 4.2679 ms at K = 16** (10.52% lower, 1.1175× speedup) and **12.1240 to 4.8419 ms at K = 64**
(60.06% lower, 2.5040× speedup). These summaries again use means of checkpoint medians. All **300 measured
comparisons** have identical scalar features, verifier logits and picks, and every paired selection timing improves.
Pruning is worth carrying into the next experiment, particularly for larger candidate sets. [4, 5]

Experiment 2(b), compiling the pruned lane-feature calculations, **failed its development correctness check**.
On the first scene with seed-0 weights at K = 16, the maximum feature difference was `8.05e-7`, but the maximum
verifier-logit difference was `1.14e-4`: **2 of 112 logits exceeded the absolute/relative tolerance**. The selected
candidate matched, and a repeat reproduced the failure. The run stopped during warmup, so **no selection-speedup
result was established**. The compilation implementation was removed; encoding reuse and eager lane pruning remain. [7]

Experiment 3 completes all **300 comparisons with matching progress gates and picks**, but the current GPU route-
progress implementation does not provide a consistent selection-speed benefit. Mean checkpoint-median selection
latency rises from **4.2425 to 4.4063 ms at K = 16** (3.86% slower). At K = 64, separate medians suggest a small
decrease, **4.8158 to 4.7852 ms** (0.64%), but GPU selection is slower in **88 of 150 paired comparisons** and its
paired mean and median differences are also slower. **Keep CPU route progress**, with experiments 1 and 2(a) enabled
and the rejected experiment 2(b)/3 implementations removed. [8–10]

Experiment 4 **passes the full cached-scene correctness and steady-state timing checks**. CUDA graph replay reduces
mean checkpoint-median selection latency from **4.2293 to 3.6411 ms at K = 16** (13.91% lower, 1.1615× speedup) and
**4.6254 to 4.4805 ms at K = 64** (3.13% lower, 1.0323×). All **300 comparisons** have bitwise-identical logits and
auxiliary outputs and identical candidate picks. Selection is faster in **299 of 300 paired timings**, with lower
p90 in every group. Keep graph replay for repeated inference alongside experiments 1 and 2(a); account for its
**43–63 ms preparation cost per checkpoint/K** and reuse the prepared graph. [11–14]

## Experiment status

| Experiment | Status | Recorded result / next measurement |
| --- | --- | --- |
| 1. Reuse the sampler's scene encoding | Passed cached-scene probe, 2026-11-30 | K = 16, three S1-EP checkpoints, 50 scenes each; 1.42–1.43× selection speedup and identical picks |
| 2(a). Prune lanes near the plans | Passed cached-scene probe, 2026-11-30 | Additional selection-latency reduction of 10.52% at K = 16 and 60.06% at K = 64; 300/300 matching features, logits and picks |
| 2(b). Compile lane-feature operations | Failed development correctness gate, 2026-11-30; code removed | First K = 16 scene passes feature tolerance and pick checks but fails logit tolerance; repeated failure, no accepted timing result |
| 2(c). Signed-distance lane raster | Deferred: needs training data and retraining | No implementation or result yet |
| 3. Compute route progress on the GPU | Full cached-scene run complete, 2026-11-30; correctness passed, GPU code removed; CPU path retained | 300/300 matching gates/picks; K = 16 selection 3.86% slower; K = 64 has no consistent paired benefit |
| 4. CUDA graphs / network compilation | CUDA graph full benchmark passed, 2026-11-30; retain for repeated inference | 300/300 identical outputs/picks; selection latency 13.91% lower at K = 16 and 3.13% lower at K = 64; startup cost must be amortized |
| 5. Train w6-EP without lane features | Deferred: needs training data and retraining | Compare closed-loop CLS against S1-EP over three training seeds, as well as runtime |

Future entries should retain their own result files and identify the baseline explicitly: an isolated optimization
or an additional change on top of previously accepted optimizations. Experiments 2(b), 2(c) and 5 have no
completed full benchmark results yet.

### Retained code and result files

After evaluation, experiments **1, 2(a) and 4** remain implemented. Experiment **2(b)** failed its correctness check;
experiment **3** passed correctness but did not improve selection speed consistently. Their implementations,
benchmark scripts, runtime switches and dedicated tests have been removed. Encoding reuse retains its existing
default; pruning and CUDA graph replay remain opt-in. This cleanup does not enable graph capture in full simulation.

Keep the full benchmark summaries and available per-scene, preparation and status records, plus the single 2(b)
failure JSON: **11 files, totaling 141.2 KiB**. Per-scene records support the exact-match checks and timing
comparisons; experiment 3's full results explain its rejection. Seven preliminary smoke-test files and the redundant
2(b) preparation CSV were removed. Checkpoints and input data are untouched. All findings remain in this document;
`future_directions.md` is unchanged.

Cleanup validation on 2026-11-30 passed 61 non-training regression tests and three CUDA graph tests. A short GPU
check of the retained combined path used seed-0 weights, five scenes and K = 16/64: all ten measured comparisons
had identical logits, auxiliary outputs and picks. Its temporary outputs are under `/tmp/dps_cleanup_cuda_graph*`;
the full benchmark evidence below was not overwritten. Recorded SHA-256 hashes still match all ten full-run files.

## Experiment 1: reuse the sampler's scene encoding

### Question and implementation

The sampler encodes the scene before generating candidates. Previously, the verifier ran its own copy of that scene
encoder again to score them. The experiment passes the sampler's existing encoding to the verifier, removing the
duplicate forward pass. It does not retrain the model or change candidate generation.

| File | Change |
| --- | --- |
| [sampling.py](../diffusion_planner/scorer/sampling.py) | Optional `return_encoding=True` returns the original scene encoding alongside candidates, before repetition across K. Existing callers still receive only candidates by default. |
| [selectors.py](../diffusion_planner/scorer/selectors.py) | `SelectionContext.encoding` carries the encoding. Both verifier selectors can use it after an initialization-time check for identical encoder weights/buffers and evaluation mode. |
| [planner.py](../diffusion_planner/scorer/planner.py) | Checks encoder compatibility during initialization and passes the sampler's encoding into each selection call. |
| [bench_selectors.py](../scripts/bench_selectors.py) | Times both paths on the same candidates, checks outputs/picks, and records configuration and hardware. |
| [Sampling tests](../tests/test_sampling.py), [verifier tests](../tests/test_verifier.py), [planner tests](../tests/test_planner_report.py) | Cover unchanged candidates and RNG state, encoding propagation, encoder-call avoidance, matching picks, and rejection of incompatible encoders. |

The runtime default reuses an available, verified encoding. `reuse_encoding=False` on the selector retains the original
path. Calls without an encoding also recompute it; the benchmark uses this behavior for its baseline.

### Run conditions

| Setting | Value |
| --- | --- |
| Run date / machine | 2026-11-30; `shubhkabaap` |
| GPU | NVIDIA GeForce RTX 4090; 24,564 MiB reported memory |
| GPU before the run | 0% utilization, 15 MiB used; only Xorg listed, no compute process in the supplied `nvidia-smi` output |
| NVIDIA driver | 580.178.04 |
| PyTorch | `2.0.0+cu118` (CUDA 11.8 build; `nvidia-smi` reports driver CUDA support as 13.0) |
| CPU thread limits | `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` |
| Selector | `verifier_ep_cv`, computed route progress |
| Checkpoints | `results/verifier/s1_ep_cv_seed{0,1,2}/best.pt` |
| Base planner / configuration | Existing `checkpoints/model.pth` and `checkpoints/args.json` |
| Scene cache | `/home/teamj/neha/nuplan/cache/test_diversity` |
| Measured scenes | First 50 files in the sorted cache, B = 1; the same scenes for every checkpoint |
| Candidates / initial noise | K = 16; noise scale 1.5; sampler default 10 solver steps |
| Training seeds | 0, 1, 2: three separately trained verifier checkpoints |
| Sampling seed | 0, reset for each checkpoint |
| Warmup | 10 iterations per checkpoint on the first scene; excluded from statistics |
| Timing | Wall-clock milliseconds with CUDA synchronization before and after each timed call; execution order alternates |
| Source data | [runtime_encoding_reuse_k16.csv](../results/runtime_encoding_reuse_k16.csv), three summary rows |

These are 50 distinct cached scenes evaluated with three checkpoints, not 150 distinct scenes. Candidates are sampled
once for each scene/checkpoint iteration and reused by both paths. The benchmark measures the real selector, including
S1-EP's CPU route-progress calculation and final choice. Model loading and the encoder-weight comparison are outside
the timed selection calls. [1, 3]

The compatibility probe before this run also confirmed that all three checkpoints load with the existing local
configuration, and that their scene encoders, route encoders and saved trajectory-normalization values match the
local planner/configuration. No replacement base checkpoint or scene cache was required.

### Selection latency

All times are milliseconds. Each row reports the median and p90 across that checkpoint's 50 measured scenes.
Calculations use the full-precision CSV; displayed values are rounded. [1]

| Training seed | Original median | Reused median | Saved | Reduction | Speedup | Original p90 | Reused p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.8317 | 4.7725 | 2.0592 | 30.14% | 1.4315× | 7.1251 | 5.2204 |
| 1 | 6.6957 | 4.7147 | 1.9810 | 29.59% | 1.4202× | 7.0668 | 5.1115 |
| 2 | 6.8280 | 4.7846 | 2.0434 | 29.93% | 1.4271× | 7.1795 | 5.1475 |
| Mean of checkpoint medians | 6.7851 | 4.7573 | 2.0279 | 29.89% | 1.4263× | — | — |

For each row, `saved = original - reused`, `reduction = 100 * saved / original`, and
`speedup = original / reused`. For the summary row, the reduction and speedup are calculated from the arithmetic
means of the original/reused checkpoint medians. This is not a pooled median over all 150 selections, or the median
of per-scene savings. The CSV does not retain individual scene timings, so those quantities cannot be recovered.

### Correctness

| Training seed | Matching measured picks | Maximum absolute logit difference |
| --- | ---: | ---: |
| 0 | 50 / 50 | 0.0 |
| 1 | 50 / 50 | 0.0 |
| 2 | 50 / 50 | 0.0 |
| Total / maximum | 150 / 150 | 0.0 |

The verifier outputs were exactly equal on the measured cases, exceeding the benchmark's `atol=1e-5, rtol=1e-5`
requirement. Every final pick matched after applying computed route progress and the selector's tie handling.
Output and pick checks also ran during warmup; the table and CSV count only measured scenes. [1, 3]

### Component timings

Medians in milliseconds, measured separately on the same inputs. Lane features are included inside verifier forward
time; route progress is included inside selection time. These columns must not be added as independent costs. [1]

| Training seed | Verifier: original | Verifier: reused encoding | Lane features | CPU route progress | Candidate sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.8427 | 3.8594 | 2.3721 | 0.6721 | 23.2577 |
| 1 | 5.7591 | 3.8299 | 2.3701 | 0.6741 | 22.7460 |
| 2 | 5.8467 | 3.8721 | 2.3812 | 0.6852 | 23.5232 |

The verifier-forward difference is about 1.93–1.98 ms, consistent with removing its duplicate encoder pass. Full
selection saves 1.98–2.06 ms. The separately timed component medians need not sum to the selector median.

### Findings and limits

- **Keep encoding reuse enabled for subsequent experiments.** All three checkpoints pass the cached-scene gate:
  selection is about 30% lower in latency, with identical measured outputs and picks.
- **Lane features remain a substantial cost.** They take about 2.37–2.38 ms per call, while the reused verifier forward
  pass takes about 3.83–3.87 ms. This supports investigating experiment 2(a/b) next. Any further saving is unmeasured.
- **CPU route progress remains about 0.67–0.69 ms.** Experiment 3 may reduce this cost; this run does not test that change.
- **The 1.43× improvement applies to selection only.** Sampling still takes about 22.75–23.52 ms, and full planning
  includes other work. No end-to-end planner latency or closed-loop CLS was measured here.
- **Coverage is K = 16 and sampling seed 0.** Three training seeds were evaluated, but this is one timing run per
  checkpoint. Other K values, sampling seeds and repeated timing sessions remain untested; no significance claim or
  confidence interval is inferred from these summary rows.
- **Use this machine's paired baseline.** The historical aegis timings used an RTX 5080 and a different environment.
  This run does not establish a new speedup over PDM+SL, which was not timed alongside it.
- **A PyTorch attention-mask conversion warning appeared.** No code change for that warning was included in this
  experiment. Both paths used the same environment and passed correctness checks; the warning's performance impact
  was not isolated.

### Reproduce the run

Run from the repository root with an otherwise idle GPU. The output path below is the recorded result file; use a
new filename for repeat measurements to preserve this run.

```bash
conda activate diffusion_planner
export NUPLAN_HOME="$HOME/neha/nuplan"
source setup/config.env
nvidia-smi

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/bench_selectors.py \
  --ckpts \
    S1EP0=results/verifier/s1_ep_cv_seed0/best.pt \
    S1EP1=results/verifier/s1_ep_cv_seed1/best.pt \
    S1EP2=results/verifier/s1_ep_cv_seed2/best.pt \
  --ep-cv S1EP0 S1EP1 S1EP2 \
  --cache_dir "$NUPLAN_HOME/cache/test_diversity" \
  --K 16 --num_scenes 50 --warmup 10 --seed 0 \
  --out results/runtime_encoding_reuse_k16.csv
```

## Experiment 2(a): conservative lane pruning

The baseline is S1-EP **with experiment 1 encoding reuse enabled**. The candidate change removes lane polygons
that cannot affect the scalar features before running the existing geometric calculations. No checkpoint weights,
training labels or feature definitions change. Experiments 2(b) and 2(c) are not included in this implementation.

A fixed-radius cutoff would be incorrect: even far from the road, features use the nearest lane's heading, speed
limit and width. The pruning in [lane_features.py](../diffusion_planner/scorer/lane_features.py) instead retains:

- Lane polygons whose bounding boxes overlap the planned corners' bounding box expanded by 4 m. This preserves
  corner containment counts and signed distances before their existing clipping limit.
- Every potential lane-under-ego winner. Point-to-polygon bounding-box distance is a lower bound; distance to
  sampled real polygon vertices supplies an upper bound on the nearest boundary distance. A lane is excluded only
  when it cannot win for any scored centre. Containing and tied lanes remain in their original order.
- Route polygons within the centres' bounding box expanded by 10 m, preserving route membership and clipped distance.

Small numerical guards make the retention rule conservative. Pruning may retain many lanes in some scenes. It has
its own costs: bounding calculations, dynamic indexing and a GPU synchronization for variable-size packing. All
these costs are inside the benchmark's pruned timings. Batches with B > 1 are processed one scene at a time; the
target benchmark uses B = 1 as in simulation.

`step_lane_features(..., prune=True)` enables the experimental path. The verifier's runtime `prune_lanes` switch and
the same optional constructor argument on both verifier selectors expose it to inference. It is **off by default**;
the experiment 1 baseline is preserved. Only scalar lane features are supported; segment features are rejected.

Development validation: 19 non-training lane-feature/model tests and 10 encoder-related regression tests passed.
The tests cover empty lanes, distant nearest lanes, overlap/heading selection, equal-distance ties, curved geometry,
clipping boundaries, batch padding, unchanged inputs and actual removal of far valid lanes. A GPU smoke probe with
seed-0 weights passed on five cached scenes at each of K = 16 and 64, including exact scalar-feature equality and
unchanged picks. The full 50-scene benchmark below now supplies the experiment's measured result.

### Run conditions and correctness

Run date: 2026-11-30. The result CSV records an RTX 4090, PyTorch `2.0.0+cu118`, three S1-EP checkpoints (training
seeds 0–2), sampling seed 0, and 10 excluded warmup iterations per checkpoint/K setting. The command sets
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. It evaluates the first 50 sorted cached scenes at B = 1, K = 16 and 64,
noise scale 1.5, with the sampler's default 10 solver steps. Both selection paths use computed route progress and
reuse the same sampler encoding. Within each comparison they receive the same candidates. [4–6]

| Check | K = 16 | K = 64 | Overall |
| --- | ---: | ---: | ---: |
| Measured scene/checkpoint comparisons | 150 | 150 | 300 |
| Exactly matching scalar features | 150 / 150 | 150 / 150 | 300 / 300 |
| Maximum absolute feature difference | 0.0 | 0.0 | 0.0 |
| Maximum absolute verifier-logit difference | 0.0 | 0.0 | 0.0 |
| Matching final picks | 150 / 150 | 150 / 150 | 300 / 300 |
| Pruned selection faster in the paired timing | 150 / 150 | 150 / 150 | 300 / 300 |

There are 50 distinct cached scenes reused across three checkpoints and two candidate counts, not 300 independent
scenes. All six groups contain 50 unique scene names. The summary medians and p90 values were recalculated from
the individual scene CSV and agree with the summary CSV. No missing or nonfinite timing values were found. [4, 5]

### Selection latency: additional gain over experiment 1

All times are milliseconds. Dense is the experiment 1 baseline, with encoding reuse already enabled. Pruned adds
lane pruning, including its bounding calculations and dynamic-packing overhead. Every median and p90 is over
50 measured scenes for that checkpoint/K setting. [4]

| K | Training seed | Dense median | Pruned median | Saved | Reduction | Speedup | Dense p90 | Pruned p90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 4.8664 | 4.3323 | 0.5341 | 10.98% | 1.1233× | 5.0827 | 4.5696 |
| 16 | 1 | 4.7525 | 4.2856 | 0.4669 | 9.82% | 1.1089× | 5.1286 | 4.6808 |
| 16 | 2 | 4.6898 | 4.1858 | 0.5040 | 10.75% | 1.1204× | 5.0703 | 4.5535 |
| 16 | Mean of checkpoint medians | 4.7695 | 4.2679 | 0.5017 | 10.52% | 1.1175× | — | — |
| 64 | 0 | 12.0932 | 4.8104 | 7.2829 | 60.22% | 2.5140× | 12.5444 | 5.8858 |
| 64 | 1 | 12.1145 | 4.8233 | 7.2913 | 60.19% | 2.5117× | 12.6037 | 5.9451 |
| 64 | 2 | 12.1643 | 4.8920 | 7.2722 | 59.78% | 2.4865× | 12.6206 | 5.9485 |
| 64 | Mean of checkpoint medians | 12.1240 | 4.8419 | 7.2821 | 60.06% | 2.5040× | — | — |

Saved time is the difference of the reported medians; reduction and speedup use the same formulas as experiment 1.
For each K's summary row, first average the three checkpoint medians and then calculate the difference and ratios.
These are not pooled medians or medians of paired per-scene differences. The per-scene CSV supports a separate
regression check: every measured pair improves. The smallest individual saving is 0.1301 ms at K = 16 and
5.3210 ms at K = 64. The p90 selection latency also improves for every checkpoint/K setting. [4, 5]

### Lane-feature timings

Medians and p90 values in milliseconds. These costs are inside selection time, not additional costs to add to it. [4]

| K | Training seed | Dense median | Pruned median | Dense p90 | Pruned p90 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 | 0 | 2.3639 | 1.8510 | 2.3978 | 1.9705 |
| 16 | 1 | 2.3629 | 1.8600 | 2.3808 | 1.9264 |
| 16 | 2 | 2.3549 | 1.8317 | 2.3655 | 1.8525 |
| 64 | 0 | 9.4998 | 2.1625 | 9.5144 | 3.1217 |
| 64 | 1 | 9.4981 | 2.1597 | 9.5129 | 3.1249 |
| 64 | 2 | 9.5106 | 2.1741 | 9.5253 | 3.1582 |

The mean checkpoint-median lane cost falls from **2.3606 to 1.8476 ms at K = 16** (21.73% lower), and from
**9.5028 to 2.1654 ms at K = 64** (77.21% lower). Pruning substantially reduces the growth in lane-feature cost
with candidate count. The number of retained lanes and GPU memory traffic were not logged, so this run does not
isolate their separate contributions to the larger saving at K = 64.

### Findings and decision

- **Carry pruning forward as the baseline for subsequent scalar-feature experiments, together with encoding reuse.**
  It saves about 0.50 ms per selection at K = 16 and 7.28 ms at K = 64, with unchanged outputs and choices throughout
  the measured comparisons. This documentation update does not change runtime defaults: `prune_lanes` remains
  opt-in and must be enabled explicitly when using that combined baseline.
- **The main benefit is cheaper selection at larger K.** With pruning, K = 64 selection takes about 4.84 ms compared
  with 4.27 ms at K = 16. This is a selection-cost result; it does not show that K = 64 gives a better driving score.
- **Lane-feature cost remains above the broader experiment 2 goal of 0.5–1 ms.** Pruned features cost about 1.85 ms
  at K = 16. The subsequent compilation attempt in experiment 2(b) failed its correctness check and was removed;
  it established no speedup. Dynamic pruning/packing also includes synchronization that compilation may not remove.
- **Use the same-run comparison.** At K = 16 this run's dense baseline is 4.7695 ms, close to experiment 1's
  4.7573 ms reused-encoding result. The 10.52% incremental reduction uses this run's baseline. There was no paired
  run of original, encoding-reuse-only, and combined code together, so no precise combined speedup over the original
  implementation is claimed here.
- **Scope remains a cached-scene benchmark.** It covers B = 1, K = 16/64, sampling seed 0, three training seeds and
  one timing session. It does not measure whole-planner latency, closed-loop CLS, segment features, training-batch
  throughput or repeated-session variability. The 300 pairs reuse the same 50 scenes; they are not independent
  evidence of generalization to every map and trajectory.

### Reproduce the paired benchmark

Use the same environment and idle-GPU setup as experiment 1. Both paths reuse the same scene encoding and candidate
trajectories. [bench_lane_pruning.py](../scripts/bench_lane_pruning.py) requires exact scalar-feature equality,
matching logits within `atol=1e-5, rtol=1e-5`, and identical selected candidates. An error stops the run.

```bash
conda activate diffusion_planner
export NUPLAN_HOME="$HOME/neha/nuplan"
source setup/config.env
nvidia-smi

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/bench_lane_pruning.py \
  --ckpts \
    S1EP0=results/verifier/s1_ep_cv_seed0/best.pt \
    S1EP1=results/verifier/s1_ep_cv_seed1/best.pt \
    S1EP2=results/verifier/s1_ep_cv_seed2/best.pt \
  --cache_dir "$NUPLAN_HOME/cache/test_diversity" \
  --K 16 64 --num_scenes 50 --warmup 10 --seed 0 \
  --out results/runtime_lane_pruning.csv
```

The recorded files are [runtime_lane_pruning.csv](../results/runtime_lane_pruning.csv) (six summary rows) and
[runtime_lane_pruning_scenes.csv](../results/runtime_lane_pruning_scenes.csv) (300 measured scene/checkpoint/K
combinations). Use a different output filename for repeat measurements to preserve this run. Timings exclude warmup
and use CUDA synchronization with alternating baseline/pruned order. Every recorded summary row has
`feature_matches == pick_matches == scenes == 50` and `max_feature_error == max_logit_error == 0`.

Compare `select_dense_ms` against `select_pruned_ms`: this measures the additional benefit over experiment 1.
`select_speedup > 1` means faster selection; below 1 means pruning overhead outweighed its saving. Also inspect
`lane_dense_ms`, `lane_pruned_ms` and their p90 columns.

### Applying pruning to a full simulation

Keep experiment 2(a)'s implementation and use it in the next benchmark. Pruning only removes polygons from the
geometric lane-feature calculation; the scene encoder still receives the original inputs. The retention rules
preserve polygons that can affect containment, unsaturated distances, or the selected lane's attributes. This is
intended to preserve the features mathematically, rather than approximate them with a fixed-radius cutoff.

The 300 exact comparisons are encouraging but cover only 50 distinct cached scenes. They do not prove equivalence
on every state reached in closed-loop simulation. Before adopting it for a large evaluation, compare dense and
pruned features, logits and picks on the same candidates at successive steps in a small representative closed-loop
run. Include off-route/deviated states and overlapping lanes, then compare whole-planner latency and driving scores
with the same scenario and sampling seeds. That validation is still pending. If many lanes survive pruning, its
packing overhead can reduce or erase the speed gain; B > 1 also processes scenes individually.

`prune_lanes=True` must be explicitly supplied to the verifier selector for simulation. Keeping these source changes
alone does not enable pruning in every run; its default remains `False`, providing the original path for comparison.

## Experiment 2(b): compile the pruned scalar geometry

**Rejected; implementation and benchmark removed after evaluation.** This experiment used
`torch.compile(fullgraph=True, dynamic=True)` with Inductor on the scalar geometry after pruning. Its baseline
already included experiment 1 encoding reuse and experiment 2(a) lane pruning; bounds and variable-length lane
packing stayed eager. It did not require training data or change checkpoint weights.

Compilation can reorder floating-point arithmetic. The benchmark required feature/logit agreement within
`atol=1e-5, rtol=1e-5`, exact lane-count/membership/selected-lane-attribute checks, and identical final picks.
Bitwise equality was reported separately. A failed check stopped the run.

On 2026-11-30, a five-scene development check requested K = 16 and 64 with seed-0 weights, sampling seed 0 and one
warmup. It stopped during the **first warmup at K = 16**, before any measured scene or K = 64 comparison. A second,
single-scene run reproduced the failure. Both used PyTorch `2.0.0+cu118` on the RTX 4090.

The repeat's failure details and preparation time are preserved in
[runtime_lane_compile_probe_compiler.json](../results/runtime_lane_compile_probe_compiler.json), copied unchanged
from the `/tmp/dps_lane_compile_verify*` run recorded in the JSON. Its redundant preparation CSV was removed. [7]

| Check on `sg-one-north_1b3f926851c35f8f`, K = 16 | Result |
| --- | --- |
| Maximum absolute scalar-feature difference | `8.046627044677734e-7` |
| Bitwise scalar-feature equality | No |
| Scalar-feature tolerance (`atol=1e-5, rtol=1e-5`) | Passed |
| Exact lane-count/membership/selected-lane-attribute checks | Passed |
| Final candidate pick | Matched |
| Maximum absolute verifier-logit difference | `1.1396408081054688e-4` |
| Logit tolerance (`atol=1e-5, rtol=1e-5`) | **Failed: 2 of 112 values** |
| Maximum difference when repeating the eager verifier | `0.0` |
| Completed measured comparisons | 0; stopped during the first warmup |
| K = 64 and checkpoints trained with seeds 1–2 | Not evaluated |
| Selection latency improvement / speedup | Not established; correctness check failed before measurement |
| Compiled graphs built in the repeat | 1 |
| Repeat's first compiled selection, including preparation | 5.1965 s |

The unchanged pick on this one case does not establish that all picks would remain unchanged. **No selection-speedup
result was established: experiment 2(b) was rejected for failing the correctness check.** The tolerance was not
loosened, and no PyTorch/Triton upgrade was made. Preparation time includes the first compiled selection; existing
compiler caches can affect it. Keep encoding reuse and eager lane pruning.

The compiled geometry module, optional dispatch hooks, dedicated tests and benchmark script have been removed.
This section preserves the finding; reproducing the rejected implementation would require restoring that code.
Experiment 2(c) remains deferred because it needs training data and retraining.

## Experiment 3: GPU route progress

**Rejected; GPU implementation and benchmark removed after evaluation.** The experiment compared the original
NumPy/CPU route-progress calculation with a batched PyTorch implementation on the GPU. Both paths enabled
experiment 1 encoding reuse and experiment 2(a) lane pruning, with lane compilation disabled. No training data,
retraining or replacement checkpoints were needed. The original CPU implementation is retained.

### Historical method and correctness checks

The GPU version preserved the reference's lane chaining, lane-order tie handling, cycle prevention, zero-point
filtering, gap segments, nonnegative progress and straight-line fallback for empty routes. Route geometry and
cumulative segment lengths used float32; endpoint projections and progress differences used float64 before the
selector's usual float32 conversion. Route chaining still used eager loops with scalar GPU-to-host synchronization.

The paired benchmark used identical candidates and alternated timing order with CUDA synchronization. Each path's
transfers, route construction and projections were included in its timing. Progress values, normalized ratios and
final scores had to agree within `atol=1e-5, rtol=1e-5`; making-progress gates and candidate picks had to match exactly.
Bitwise progress equality was recorded separately. No `torch.compile` was used.

### Full benchmark: correctness passes; retain CPU route progress

The user-run benchmark on 2026-11-30 completed all six checkpoint/K groups: training seeds 0–2, K = 16 and 64,
the first 50 sorted cached scenes per group, B = 1, sampling seed 0 and 10 excluded warmups. The environment was
PyTorch `2.0.0+cu118` on an RTX 4090, with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Both paths used encoding reuse,
lane pruning and computed route progress; lane compilation was disabled. The JSON reports `completed=true`, no
failure and 300 measured comparisons. These reuse **50 distinct scenes**, rather than 300 independent scenes. [8–10]

All six summary medians/p90s and maximum errors were recalculated from the per-scene CSV and agree with the summary.
Each group has 50 unique scene names, with no duplicate model/K/scene keys, missing values or nonfinite timings.
The saved full-precision results agree with the rounded console output supplied by the user.

| Correctness check | Result |
| --- | --- |
| Progress values within `atol=1e-5, rtol=1e-5` | 300 / 300 comparisons |
| Bitwise-identical progress arrays | 192 / 300 comparisons (32 / 50 in each group) |
| Exactly matching making-progress gates | 300 / 300 comparisons |
| Exactly matching final candidate picks | 300 / 300 comparisons |
| Maximum raw-progress difference | `6.866455078125e-5` m, approximately **0.069 mm** |
| Maximum normalized-progress-ratio difference | `1.3113021850585938e-6` |
| Maximum final combined-score difference | `3.5762786865234375e-7` |

The tolerance combines absolute and relative terms: `abs(actual - reference) <= 1e-5 + 1e-5 * abs(reference)`.
A raw-progress difference above `1e-5` metres can therefore pass when the reference distance is sufficiently large.
This is numerical agreement with unchanged measured decisions, not bitwise equality or a new closed-loop score.
Unlike experiment 2(b), no numerical-output tolerance or pick check failed. [8, 9]

#### Selection latency

All times are milliseconds. Each checkpoint row is a median or p90 over its 50 measured scenes. Positive latency
change means the GPU path is slower; negative means faster. Both paths already include experiments 1 and 2(a). [8]

| K | Training seed | CPU median | GPU median | GPU − CPU | Latency change | CPU p90 | GPU p90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 4.3503 | 4.4692 | +0.1189 | +2.73% | 4.6235 | 4.7854 |
| 16 | 1 | 4.2217 | 4.3851 | +0.1634 | +3.87% | 4.5640 | 4.6044 |
| 16 | 2 | 4.1556 | 4.3647 | +0.2091 | +5.03% | 4.5522 | 4.5191 |
| 16 | Mean of checkpoint medians | 4.2425 | 4.4063 | +0.1638 | +3.86% | — | — |
| 64 | 0 | 4.7835 | 4.7436 | −0.0399 | −0.83% | 5.8552 | 5.7619 |
| 64 | 1 | 4.7971 | 4.7814 | −0.0156 | −0.33% | 5.8320 | 5.7354 |
| 64 | 2 | 4.8669 | 4.8307 | −0.0362 | −0.74% | 5.8778 | 5.9108 |
| 64 | Mean of checkpoint medians | 4.8158 | 4.7852 | −0.0306 | −0.64% | — | — |

Summary rows first average the three checkpoint medians, then calculate `GPU − CPU` and
`100 * (GPU / CPU - 1)`. They are not pooled medians or medians of the individual paired differences.

At K = 64, that distinction changes the interpretation. Comparing GPU and CPU timings for each scene/checkpoint
pair gives the following results; **positive paired differences mean slower GPU selection**. [9]

| K | GPU faster in paired selections | GPU slower in paired selections | Mean paired GPU − CPU (ms) | Median paired GPU − CPU (ms) |
| --- | ---: | ---: | ---: | ---: |
| 16 | 39 / 150 | 111 / 150 | +0.1796 | +0.1686 |
| 64 | 62 / 150 | 88 / 150 | +0.0302 | +0.0606 |

Thus the small K = 64 decrease between separate medians is not a consistent per-scene improvement. Differences of
medians need not equal medians of paired differences. Tail latency is mixed too: p90 improves for two K = 64
checkpoints and worsens for one. This is one timing session; no repeat-session uncertainty or significance claim
has been established.

#### Route-progress component and decision

The route-progress component itself has a **higher median GPU cost in all six groups**. Averaging checkpoint medians
gives **0.6865 → 0.9631 ms at K = 16** (+40.31%) and **0.8336 → 0.9783 ms at K = 64** (+17.35%). These costs are
inside selection, not additional costs to add to it. Separately timed component medians need not add up to the
selection median. [8]

Moving this small calculation to the GPU did not produce the expected saving in the current implementation.
Numerous small tensor operations and scalar synchronization during route chaining are plausible overhead sources;
the benchmark did not profile their individual contributions. The attention-mask conversion warning was also
present, as in earlier runs; its effect was not isolated and it is not evidence that GPU progress failed.

**Decision: retain the original NumPy/CPU route-progress implementation.** Correctness passed on these cached
scenes, but K = 16 selection is consistently slower by checkpoint median and K = 64 offers no consistent paired
benefit. The GPU functions, selector switch, dedicated tests and benchmark have been removed. Experiments 1 and
2(a) remain. This conclusion concerns the tested implementation, hardware and workload; full-planner latency,
closed-loop CLS, other sampling seeds and repeated timing sessions were not measured.

### Retained evidence

The full run's summary CSV, 300 paired scene records and status JSON are preserved. They support the numerical
checks and the paired timing analysis above, including the K = 64 result that separate medians alone obscure. [8–10]
The preliminary five-scene files were superseded by this full benchmark and removed. Reproducing the rejected GPU
path would require restoring its implementation and benchmark.

## Experiment 4: CUDA graph replay of the timestep network

This implements the **CUDA graphs** option in the experiment plan. It records the existing GPU operations for the
verifier's kinematic/lane projections, timestep decoder and prediction heads, then replays them with fresh inputs.
No `torch.compile`, kernel fusion or reduced precision is introduced. No training data or retraining is required.

Both paths use the accepted baseline: **experiment 1 encoding reuse and experiment 2(a) eager lane pruning**, with
**NumPy/CPU route progress**. The rejected experiment 2(b) compilation and experiment 3 GPU progress code has been removed.
CUDA graph replay itself is opt-in; `model.timestep_runner` defaults to `None`.

### Capture boundary and implementation

Scene/route encoding, scene masks, lane geometry, CPU route progress and final candidate selection stay outside the
graph. The route encoder filters valid batch rows dynamically, and lane pruning packs a variable number of polygons;
these cannot be captured unchanged into the fixed-shape network graph. Their costs remain in **both full-selection
timings**. The graph receives the resulting memory, padding mask, candidates and scalar lane features.

- [model.py](../diffusion_planner/scorer/model.py) separates the timestep decoder/heads into a shared method and allows
  the existing token projection to consume precomputed lane features. Ordinary forward still uses the same path
  with on-demand features. Fixed current-pose and metric-index tensors are device buffers excluded from checkpoints;
  known repeat output sizes are supplied explicitly. These remove capture-incompatible host transfers/synchronization
  while preserving constant values and tensor results. Model weights and checkpoint keys are unchanged.
- [cuda_graph_verifier.py](../diffusion_planner/scorer/cuda_graph_verifier.py) warms up and captures one graph for one
  checkpoint/input signature. Every replay copies fresh inputs, runs the graph and clones its outputs, so later
  replays cannot overwrite tensors returned by an earlier call. Input/output copy costs are included in timings.
- [bench_cuda_graph.py](../scripts/bench_cuda_graph.py) alternates eager/graph timing order on identical candidates,
  synchronizes CUDA around each timed call, and compares both network outputs and complete verifier forwards.

The capture-enabling changes to constants and repeat operations are shared by the eager and graph paths. Thus the
paired benchmark isolates graph replay after that shared refactor; historical timings from experiments 1–3 are not
its exact paired baseline. `network_*_ms` times only the captured subset, excluding `encode()`/route encoding and lane
geometry. It is not directly equivalent to the plan's broader historical 1.5 ms network component. Use
`select_eager_ms` versus `select_graph_ms` for the incremental selection benefit; do not add component medians to it.

### Correctness, startup and runtime constraints

Logits and every auxiliary output must satisfy `atol=1e-5, rtol=1e-5`; final candidate picks must match exactly.
The CSV also records bitwise equality and maximum absolute differences. Failures stop the run and leave a status
record plus any completed measurements. The benchmark checks that pruning remains enabled and uses the retained
NumPy route-progress path. Lane compilation is no longer implemented.

Preparation runs three network warmups and captures once for each checkpoint/K, outside reported steady-state
timings. Its wall time and change in allocated GPU bytes are logged separately; the allocation change is not a peak
memory measurement. New shapes, strides, dtypes or devices require an explicitly prepared new runner and raise an
error otherwise. There is no automatic capture hidden in timed calls. The runner targets B = 1, scalar lane features,
eval mode, disabled gradients/autocast, fixed weights and single-threaded execution. Moving/replacing the model or
changing its inference configuration requires a new runner.

Graph preparation is a startup cost that a full simulation must account for. Graph buffers also retain GPU memory.
The experiment measures warmed-up selection, not full-planner latency, driving quality or deployment under concurrent
workers. It is not automatically enabled for simulation by retaining these files.

### Regression coverage

The retained graph tests cover replay after changing scene inputs, masks, routes and candidates; preservation of
earlier outputs; and rejection of unsupported signatures and training/gradient contexts. Lane-feature, encoding,
timestep, sampling, planner and checkpoint tests cover the accepted baseline. The earlier five-scene development
files were removed after the full benchmark below superseded them.

### Full benchmark: retain graph replay for repeated inference

The user-run benchmark on 2026-11-30 completed all six checkpoint/K groups: training seeds 0–2, K = 16 and 64,
50 sorted cached scenes per group, B = 1, sampling seed 0, 10 excluded selector warmups and three network warmups
per graph capture. The environment was PyTorch `2.0.0+cu118` on the RTX 4090 with `OMP_NUM_THREADS=1` and
`MKL_NUM_THREADS=1`. Both paths used encoding reuse, eager lane pruning and CPU route progress. Only the timestep
network used CUDA graph replay on the candidate path; lane-feature compilation was disabled. [11–14]

The status records `completed=true`, no failure, 300 measured comparisons and exactly six captures, one per
checkpoint/K. All summary medians/p90s were independently recalculated from the per-scene file and agree with the
summary CSV. Each group contains 50 unique scene names, with no duplicate model/K/scene keys, missing values or
nonfinite timings. The 300 comparisons reuse **50 distinct scenes**, rather than 300 independent scenarios.

| Correctness check | K = 16 | K = 64 | Overall |
| --- | ---: | ---: | ---: |
| Bitwise-identical verifier logits | 150 / 150 | 150 / 150 | 300 / 300 |
| Bitwise-identical auxiliary outputs | 150 / 150 | 150 / 150 | 300 / 300 |
| Maximum absolute logit difference | 0.0 | 0.0 | 0.0 |
| Maximum absolute auxiliary difference | 0.0 | 0.0 | 0.0 |
| Exactly matching selected candidates | 150 / 150 | 150 / 150 | 300 / 300 |

These checks exceed the benchmark's numerical-tolerance requirement. They establish unchanged measured outputs
and choices for these cached inputs; no new closed-loop driving score or full-planner latency was measured. [11, 12]

#### Selection latency

All times are milliseconds, using the full-precision CSV for calculations and rounded values for display. Each
checkpoint row reports a median and p90 over 50 measured scenes. Eager is the same-run baseline, already using
encoding reuse, lane pruning and the shared capture-enabling refactor described above. [11]

| K | Training seed | Eager median | Graph median | Saved | Reduction | Speedup | Eager p90 | Graph p90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 4.2750 | 3.6846 | 0.5904 | 13.81% | 1.1602× | 4.5194 | 3.9325 |
| 16 | 1 | 4.1773 | 3.5881 | 0.5892 | 14.11% | 1.1642× | 4.5334 | 3.9251 |
| 16 | 2 | 4.2356 | 3.6506 | 0.5849 | 13.81% | 1.1602× | 4.6279 | 4.0321 |
| 16 | Mean of checkpoint medians | 4.2293 | 3.6411 | 0.5882 | 13.91% | 1.1615× | — | — |
| 64 | 0 | 4.6243 | 4.4915 | 0.1327 | 2.87% | 1.0296× | 5.6484 | 5.5631 |
| 64 | 1 | 4.6254 | 4.4917 | 0.1336 | 2.89% | 1.0297× | 5.6550 | 5.5725 |
| 64 | 2 | 4.6264 | 4.4582 | 0.1682 | 3.64% | 1.0377× | 5.7064 | 5.5640 |
| 64 | Mean of checkpoint medians | 4.6254 | 4.4805 | 0.1449 | 3.13% | 1.0323× | — | — |

`Saved = eager - graph`, `reduction = 100 * saved / eager`, and `speedup = eager / graph`. Summary rows first average
the three checkpoint medians, then calculate these differences and ratios. They are not pooled medians or medians
of individual paired savings.

The individual paired timings confirm the benefit, including at K = 64, where experiment 3's summary medians were
misleading about consistency. Positive savings below mean graph replay is faster. [12]

| K | Faster graph selections | Mean paired saving (ms) | Median paired saving (ms) | Smallest paired saving (ms) |
| --- | ---: | ---: | ---: | ---: |
| 16 | 150 / 150 | 0.5735 | 0.5690 | 0.3753 |
| 64 | 149 / 150 | 0.1433 | 0.1396 | −0.0008 |

The sole slower K = 64 pair differs by about 0.000816 ms (0.816 microseconds). Selection p90 improves in all six
checkpoint/K groups. This supports a consistent steady-state improvement within this timing session, with a larger
benefit at K = 16. It does not measure variability across repeated timing sessions.

#### Captured network and startup cost

The captured network's mean checkpoint-median cost falls from **1.0027 to 0.4366 ms at K = 16** (56.46% lower),
and **1.0122 to 0.8203 ms at K = 64** (18.97% lower). These include replay input/output copies and are already part
of selection time. They exclude route encoding and lane geometry. The larger relative gain at K = 16 is consistent
with launch overhead making up more of a smaller workload; this is an interpretation, not a separate profiler result.
The benchmark does not establish the plan's historical full-network target by directly comparing those different
component definitions. [11]

| K | Training seed | Preparation (ms) | Additional allocated memory (MiB) | Approximate calls to recover preparation |
| --- | --- | ---: | ---: | ---: |
| 16 | 0 | 44.04 | 8.46 | 75 |
| 16 | 1 | 43.26 | 8.46 | 74 |
| 16 | 2 | 43.37 | 8.46 | 75 |
| 64 | 0 | 46.07 | 9.26 | 348 |
| 64 | 1 | 62.41 | 9.26 | 468 |
| 64 | 2 | 62.80 | 9.26 | 374 |

Preparation includes the three network warmups, allocations and capture. The allocation change is not peak GPU
memory. Approximate recovery counts are `ceil(prepare_ms / (eager_median_ms - graph_median_ms))`, assuming that
checkpoint's median saving persists and the prepared graph is reused without recapture. They are estimates, not
measured full-simulation break-even points. The 50 measured selections per graph alone do not recover preparation
cost. Rebuilding a graph for every selection or frequently between short scenarios would erase the gain. [11, 13]

#### Decision and remaining scope

**Keep experiment 4's implementation for repeated inference**, alongside experiment 1 encoding reuse and experiment
2(a) lane pruning. Keep CPU route progress; experiment 2(b) compilation and experiment 3 GPU progress were removed.
Graph replay is especially useful at K = 16; K = 64 has a smaller but consistent warmed-up benefit and needs more
reuse to amortize setup. Capture once for each stable checkpoint/input signature, then reuse it across selections.

This documentation update does not enable replay by default or integrate automatic graph preparation into the
simulation planner. `timestep_runner` still defaults to `None`; the benchmark explicitly prepares and installs it.
Before a full deployment, account for graph lifetime, fixed signatures, preparation/memory costs and complete
planner timing. Cached correctness checks do not establish driving-score changes, multi-worker behavior or every
future input. No precise combined speedup over the original pre-experiment implementation is inferred by multiplying
results from separate runs. The attention-mask warning appeared again, but its performance contribution was not
isolated and all output checks passed.

### Reproduce the full paired benchmark

From the repository root, use the existing activated environment and configured `NUPLAN_HOME`, with an otherwise
idle GPU. The three checkpoints and cached test scenes are sufficient. The script sets all baseline switches itself.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/bench_cuda_graph.py \
  --ckpts \
    S1EP0=results/verifier/s1_ep_cv_seed0/best.pt \
    S1EP1=results/verifier/s1_ep_cv_seed1/best.pt \
    S1EP2=results/verifier/s1_ep_cv_seed2/best.pt \
  --cache_dir "$NUPLAN_HOME/cache/test_diversity" \
  --K 16 64 --num_scenes 50 --warmup 10 --graph_warmup 3 --seed 0 \
  --out results/runtime_cuda_graph.csv
```

The recorded run produced six checkpoint/K summaries and 300 measured comparisons. Files:

- `results/runtime_cuda_graph.csv`: selection/network medians and p90s, numerical errors and match counts.
- `results/runtime_cuda_graph_scenes.csv`: each paired scene timing and its output/pick checks.
- `results/runtime_cuda_graph_preparation.csv`: graph preparation time and allocated-byte change per checkpoint/K.
- `results/runtime_cuda_graph_status.json`: run configuration, completion flag, capture count and any failure.

Use a new output filename for repeat runs. Check `completed=true`, all output/pick checks, the paired selection
latencies, p90s and preparation costs before accepting replay for subsequent runs. `select_speedup > 1` means faster
selection; below 1 means slower. Preserve this recorded run by choosing a new output filename when repeating it.

## Sources and run provenance

1. [Experiment 1 CSV](../results/runtime_encoding_reuse_k16.csv): authoritative full-precision measurements for the
   tables and calculations. It agrees with the user-supplied console output dated 2026-11-30, which also supplies
   the machine name, pre-run GPU state, driver version and attention-mask warning.
2. [Speed experiment plan](future_directions.md#speed-experiments) and
   [historical speed results](run_status.md#speed-2026-11-28-clean): experiment definitions and earlier aegis context.
3. [Benchmark implementation](../scripts/bench_selectors.py): scene selection, sampling, timing, correctness checks
   and summary definitions. The run used branch `speed-experiments`, checkpoint-import commit `d5de295`, plus the
   then-uncommitted experiment 1 implementation described above. That commit alone does not contain the optimization.
4. [Experiment 2(a) summary CSV](../results/runtime_lane_pruning.csv): all six full-precision checkpoint/K summaries,
   including timing medians/p90s, correctness checks and recorded environment settings.
5. [Experiment 2(a) per-scene CSV](../results/runtime_lane_pruning_scenes.csv): the 300 measured comparisons used to
   verify summary calculations, matching outputs/picks, distinct scene counts and individual timing regressions.
6. [Lane-pruning benchmark](../scripts/bench_lane_pruning.py): experiment 2(a)'s paired comparison and correctness
   gates. It ran with the experiment 1 and 2(a) working-tree changes; no later optimization is included.
7. [Experiment 2(b) repeated precheck](../results/runtime_lane_compile_probe_compiler.json): configuration,
   compiler timing, feature/logit differences, matched pick and identical repeated eager logits for the failed case.
8. [Experiment 3 full summary](../results/runtime_route_progress.csv): six checkpoint/K timing summaries and
    correctness counts, with encoding reuse/pruning enabled and compilation disabled.
9. [Experiment 3 full per-scene results](../results/runtime_route_progress_scenes.csv): 300 measured pairs used to
    verify summary calculations, exact picks, distinct scene counts and paired latency differences.
10. [Experiment 3 full run status](../results/runtime_route_progress_status.json): completed run, no failure,
    all three checkpoints, 50 scenes, K = 16/64 and the recorded environment/configuration.
11. [Experiment 4 full summary](../results/runtime_cuda_graph.csv): all six checkpoint/K timing summaries and exact
    output/pick match counts, with the accepted baseline optimizations enabled.
12. [Experiment 4 full scene records](../results/runtime_cuda_graph_scenes.csv): 300 paired comparisons supporting
    summary reconciliation, exact-output checks and per-scene latency savings.
13. [Experiment 4 full preparation record](../results/runtime_cuda_graph_preparation.csv): startup times and allocated
    GPU memory changes for six graphs, separate from steady-state timings.
14. [Experiment 4 full run status](../results/runtime_cuda_graph_status.json): complete run, no failure, six captures
    and explicit configuration/environment settings.

SHA-256 of the recorded full-run result files:

```text
ba6f56946962c3c761fe8c463f598f2f2c29111257dd6af23a168914013add9b  runtime_encoding_reuse_k16.csv
4cd3c4851d9191268465236b159705cfdf01fda6340a8fcf2e29796f09b11a2d  runtime_lane_pruning.csv
46b74df995bdb2b1c85d85b7a4f2dee29a299649ecca0418d7bb190ea1a8ca5d  runtime_lane_pruning_scenes.csv
bfb415bda1c13f5358cc626444d00d37000ca4631e7549da0df9ed567e7c9801  runtime_route_progress.csv
f4b58eb43247b6fc893d8658b81e5288365a907e1dcd35dfe34a586912630d45  runtime_route_progress_scenes.csv
f31b60449650f00b6eca80c8331b272d5fa189dcfb9899b164ec73dc389018e7  runtime_route_progress_status.json
dc8f99eacba45c1944d2a1dd8ea66ccb974ce6756916805268037dcf164b7dfc  runtime_cuda_graph.csv
9449c43869c8829121c62e073b8e26f980b21ed13ff7283680ccaaea20144882  runtime_cuda_graph_scenes.csv
cacd8b5317ba0ef71545385524f557be853119bfbcc30139a1e0ca855bb9ccab  runtime_cuda_graph_preparation.csv
9bfb549851271a7a4aac067f11b9f9bb66135563f08789feacd736961043f860  runtime_cuda_graph_status.json
```
