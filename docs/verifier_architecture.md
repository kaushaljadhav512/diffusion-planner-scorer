# Verifier architecture

How the learned verifier is built, trained and run: the per-step (timestep) model behind w6, S1, S1-EP and the final
learned selector, `ps_safety`. Results live in [run_status.md](run_status.md); S1-EP's training target, which
`ps_safety` keeps, is in [s1_ep_architecture.md](s1_ep_architecture.md).

Code: `diffusion_planner/scorer/`: `model.py` (`Verifier`, `_timestep_forward`), `lane_features.py` (per-step lane
values), `train.py`, `metrics.py` (`combined_score`), `selectors.py` (`VerifierSelector`, `verifier_ep_cv`).

## Lineage

All offline numbers: cv labels, split seed 0, 5,970 validation samples, 30 epochs, 3 seeds, best epoch by validation
regret (random 0.0625, PDM+SL 0).

| Model | Flag | What changed | Val regret | Kept? |
| --- | --- | --- | --- | --- |
| w5 | `--arch plan` | one token per candidate (80 poses flattened), candidates self-attend | 0.0370 ± 0.0007 | no |
| w6 | `--arch timestep` | 41 tokens per candidate, one per scored state; per-metric readouts | 0.0352 ± 0.0013 | base |
| w7 | `--objective classify` | w6 with one pooled score per candidate, softmax over the 16 | 0.0364 ± 0.0004 (top-1 0.848) | no |
| **S1** | `--step-lane scalars` | w6 + 14 exact lane values per step | **0.0324 ± 0.0010** | yes |
| S2 | `--step-lane segments` | S1 + attention pool over the 36 nearest lane segments per step | 0.0327 ± 0.0010 | no: no gain, 20% slower |
| S1-EP | `--progress-mode ep_cv` | S1 retrained on a CLS-style progress target, progress computed | 0.0196 (own target) | base of `ps_safety` |
| **`ps_safety`** | `--step-weight 1 --step-metrics collision ttc --agg-tau 0.2 --speed-skip-current` | S1-EP + per-step collision and TTC labels, sharper max over steps | 0.0192 (seed 0, S1-EP's target) | **final** |

What each step bought: per-step queries (w5 → w6) raised within-scene collision pair accuracy from 0.57 to 0.78 and
improved TTC, but left drivable area at 0.57. The lane values (w6 → S1) lifted drivable pair accuracy to 0.66. The
per-step labels (S1-EP → `ps_safety`) lifted collision pair accuracy from 0.752 to 0.804 (seed 0) at the cost of
drivable (0.683 → 0.630).

## Inputs

One sample is one simulation step: the normalized scene tensors DP itself reads, plus K = 16 candidate ego plans. All
in ego's frame.

| Input | Shape | Contents |
| --- | --- | --- |
| `neighbor_agents_past` | 32 × 21 × 11 | 32 nearest agents (pedestrians and cyclists capped at the nearest 10), 2 s of history |
| `static_objects` | 5 × 10 | pose, size, type |
| `lanes` (+ speed limit, has-limit) | 70 × 20 × 12 | centerline, direction, left and right boundary offsets, traffic-light one-hot |
| `route_lanes` | 25 × 20 × 12 | lanes on the route |
| `ego_current_state` | 10 | only the pose is non-zero: DP zeroes speed, acceleration and steering at inference |
| `candidates` | 16 × 80 × 4 | DP plans (x, y, cos, sin) at 0.1 s for 8 s; the model reads the first 40 poses |

Candidates come from DP's sampler at initial-noise std 1.5. Because the ego token carries no motion, the ego's speed is
visible only through the plans (S1-EP's progress target reads it from the simulation instead).

## Scene memory (keys and values)

DP's frozen encoders (EMA weights, `no_grad`, eval mode) turn the scene into 109 tokens of width 192:

| Tokens | Count | One token is |
| --- | --- | --- |
| Agents | 32 | one track, MLP-Mixer over 21 steps, mean-pooled; position = latest pose + type |
| Static objects | 5 | one object; position = pose + type |
| Lanes | 70 | one lane, MLP-Mixer over 20 points, **mean-pooled**; position = **midpoint only** |
| Route | 1 | DP's route encoder over all route points, mean-pooled |
| Ego | 1 | the verifier's own MLP over `ego_current_state` (constant in practice) |

The 107 agent, object and lane tokens pass through DP's 3-block fusion self-attention, then with the route token
through a trainable `scene_proj` (192 → 192), the only trainable step on the scene side. Empty slots are masked
(`scene_padding_mask`; slot 0, route and ego never are). The memory is repeated K times so each candidate attends to
its own copy.

Mean-pooling each lane into one vector placed at its midpoint is why drivable area could not be learned from attention
alone: no query can recover "corner 0.2 m past the boundary" from it. S1's lane values add that geometry exactly.

## Step tokens (queries)

Each candidate becomes 41 tokens: the current state (ego at the origin) plus the 40 poses PDM scores (4 s at 0.1 s).

- 9 kinematic features per step: pose (x, y, cos, sin, DP's normalizer), finite-difference velocity / 10, acceleration
  / 5 (clamped), speed / 10. MLP 9 → 384 → 192, plus a learned time embedding [41, 192].
- **S1's 14 lane values per step** (`lane_features.py`, computed without gradient from DP's raw lane points, in the
  state's own frame): signed distance of each of ego's 4 corners to the lanes; number of lane polygons touched; centre
  on a route lane, and its signed distance to the route lanes; heading relative to the lane under ego; that lane's
  speed limit, has-limit and red light; lateral offset from the lane's middle; lane width.

## Decoder

Two `nn.TransformerDecoderLayer`s, d = 192, 6 heads of 32, FFN 768, GELU, pre-norm, dropout 0.1. Per layer:
self-attention over the 41 steps of one candidate (unmasked, bidirectional), cross-attention to the 109 scene tokens,
feed-forward. The 16 candidates are folded into the batch, so **candidates never attend to each other**; within-scene
contrast comes only from the ranking loss and the progress normalization. About 1.5 M trained parameters over 1.9 M
frozen.

## Readouts and score

| Metric (PDM type, CLS weight) | Readout from the 41 step vectors |
| --- | --- |
| No at-fault collision, drivable area, driving direction (multipliers) | per-step failure logit, smooth max τ · logsumexp(l / τ) over steps (τ = 1 by default, 0.2 in `ps_safety`) |
| TTC (5) | same smooth max |
| Speed limit (4) | per-step compliance, mean over steps (steps 1–40 with `--speed-skip-current`, as in `ps_safety`; step 0 is the current state) |
| Comfort (2) | attention pooling with a learned query |
| Progress (5) | S1: raw metres from the last step (softplus × 10 m), gated by predicted safety, divided by the best of the 16. S1-EP: computed from the plan, not learned |

```
score_k = P_coll · P_drive · P_dir · (5 P_prog + 5 P_ttc + 4 P_speed + 2 P_comf) / 16
```

The highest score is executed; ties go to the lowest index. PDM-Closed itself drops the speed-limit term; the labels
use CLS weights because PDM-selected runs lost 2–3 points of speed-limit compliance
([headroom_report.md](headroom_report.md)).

The smooth max is bounded by max_t l_t ≤ τ · logsumexp(l / τ) ≤ max_t l_t + τ log 41 (3.71 at τ = 1, 0.74 at
τ = 0.2), so at τ = 1 safe steps add up: reporting P(fail) = 1% needs every step near −8.3. τ = 0.2 makes it close to
a hard max, which the per-step labels need (τ = 1 with them lost 3.7 CLS). The step head has no bias init, so an untrained model starts at P(fail) ≈
0.98; the comment in `__init__` claiming P(pass) ≈ 0.98 is wrong.

## How PDM computes each label

Labels come from tuplan_garage's `PDMScorer` through `PDMCandidateScorer` (`pdm_scoring.py`). Before scoring, PDM
tracks each plan with an LQR controller and kinematic bicycle model (metrics score the tracked states, which the
verifier never sees), forecasts agents (constant velocity for `metrics_cv`, logged futures for `metrics_oracle`), and
builds ego's real footprint at each of the 41 states. Three per-step flags are shared: a corner outside every drivable
polygon (lanes, connectors, car parks); corners spread over several polygons with none holding all four; centre in no
on-route polygon.

| Metric | Rule | What the verifier lacks |
| --- | --- | --- |
| No at-fault collision (1 / 0.5 / 0) | footprint intersects an object at any step; at fault if active front, stopped track, or lateral while in multiple lanes or off-road. Agent hit 0, static object 0.5 | fault rules need relative heading and motion, inferred from past tracks |
| Drivable area (1 / 0) | any corner off every drivable polygon at any step, zero tolerance | exact polygons (S1's corner distances approximate them on DP's 70 lanes; no car parks) |
| Driving direction (1 / 0.5 / 0) | longest contiguous stretch off route lanes: < 2 m → 1, 2–6 m → 0.5, more → 0 | a distance rule, read by an any-step smooth max |
| Progress (0–1) | route-centerline distance from step 0 to 40, × the three multipliers, ÷ the best of the 16 (all 1 if the best ≤ 0.1 m) | none in structure |
| TTC (1 / 0) | footprint projected 0, 0.3, 0.6, 0.9 s along heading at current speed hits an object ahead (or not behind, when in multiple lanes, off-road or in an intersection); speeds < 0.005 m/s skipped | tracked speed and agents' positions up to 0.9 s past each step |
| Speed limit (0–1; ours, not PDM's) | max(0, 1 − mean overspeed / 2.23 m/s) over 40 steps; limit = highest of the lanes holding the centre | matching each step to its lane (S1 adds the lane's limit per step) |
| Comfort (1 / 0) | 6 bounds on Savitzky–Golay-smoothed tracked states at all steps: longitudinal accel −4.05 to 2.40 m/s², lateral ≤ 4.89, jerk ≤ 8.37 m/s³, longitudinal jerk ≤ 4.13, yaw rate ≤ 0.95 rad/s, yaw accel ≤ 1.93 rad/s² | an any-step rule read by attention pooling; yaw rate and jerk not given as features |

PDM's rule for drivable area (lanes, connectors and car parks, zero tolerance) is stricter than CLS's (whole drivable
layer, 0.3 m tolerance), so part of drivable-area regret may not cost CLS.

## Training

- **Labels:** `train-labels-2k`, 59,760 samples from 1,992 scenarios ([label_report.md](label_report.md)). Target:
  `metrics_cv`, what PDM+SL sees at test time. Split by scenario, 10% validation with `--split-seed 0` (53,790 / 5,970).
- **Loss:** BCE on all 7 metric outputs with soft targets (0.5 labels kept) + 3 × listwise ranking (cross-entropy
  between softmax over the 16 of target and predicted combined scores, temperature 0.02) + smooth L1 on raw progress
  (S1). S1-EP sets `--progress-weight 0` and overwrites the progress column.
- **Per-step loss (`ps_safety`):** BCE on the collision and TTC columns of the per-step logits against PDM's per-step
  events (sidecar `~/nuplan/labels/train-labels-2k-step`, `scripts/make_step_sidecar.py`), weight 1, positive weights
  √(negatives / positives) (`--step-pos-weight 9.8 5.3 10.8 6.2`). Applying it to all five per-step metrics through
  the one shared step head hurt collision ranking, so `ps_safety` uses collision and TTC only.
- **Optimization:** AdamW lr 3e-4, weight decay 0.01, OneCycle with 10% warm-up, batch 64 samples, gradient clip 1.0,
  30 epochs. Keeps `best.pt` (lowest validation regret) and `last.pt`. The best epoch is picked on the set results
  are reported on, which flatters every run slightly.
- **Overfit check:** 100 samples, batch 16, lr 1e-3, 50 epochs reaches regret 0.0004 with the ranking loss; BCE alone
  stalls at 0.019.

S1 training command (seeds 0–2; S1-EP's is in [s1_ep_architecture.md](s1_ep_architecture.md), `ps_safety`'s in
`results/verifier/README.md`):

```bash
python -m diffusion_planner.scorer.train --data ~/nuplan/labels/train-labels-2k --out runs/s1_step_lane_scalars/seed<s> \
  --labels cv --split-seed 0 --arch timestep --epochs 30 --seed <s> --step-lane scalars
```

## Evaluation and inference

- **Offline** (every epoch): regret = best target score − target score of the pick; top-1 = pick among the best;
  references first, random and PDM. Within-scene pair accuracy per metric on mixed samples is the most useful
  diagnostic (`scripts/diagnose_verifier.py`). Offline regret has misranked closed loop three times; CLS decides.
- **Closed loop:** `SELECTOR=verifier` (or `verifier_ep_cv` with `VERIFIER_RAW=computed` for S1-EP and `ps_safety`) in `scripts/run_sim.sh`, with
  `VERIFIER_CKPT` (default `results/verifier/ps_safety/best.pt`) and `VERIFIER_TAG` naming the run.
  Batch scripts: `scripts/batches/run_cl.sh`, `run_s1_ep_cv.sh`.
- **Runtime** (RTX 5080, no contention, K = 16): w6 3.7 ms per step, S1 and S1-EP 6.5 ms, of which 2.9 ms are the
  per-step lane values and 2.2 ms the verifier's own DP encoder pass (`VerifierSelector` does not reuse the sampler's
  encoding yet). The lane values grow with K (1.5 / 2.9 / 11.2 ms at K = 4 / 16 / 64). In closed loop S1-EP selects in
  7.7 ms against PDM+SL's 30.6 ms; full table in [run_status.md](run_status.md), "Speed". Fast inference (default
  since 2026-12-01: the sampler's encoding reused, lanes pruned, the timestep network replayed as a CUDA graph) brings
  `ps_safety` to 4.3 ms at K = 16 and 5.2 ms at K = 64 with the same picks; see [speed_experiments.md](speed_experiments.md).

## Known limitations

- Collision ranking within a scene: in the pedestrian scenes S1 rated colliding and safe candidates alike (pair
  accuracy 0.25 in one), so progress decided the pick ([s1_closed_loop_diagnosis.md](s1_closed_loop_diagnosis.md)).
  `ps_safety`'s per-step labels improve collision ranking, but no exact per-step agent geometry is given, only
  attention to pooled agent tokens (per-step agent scalars are a stretch direction in
  [future_directions.md](future_directions.md)).
- Reactive agents: `ps_safety` trails `pdm_sl` by 2.1 CLS on the full Test14-hard, mostly on progress; it was trained
  only on states from non-reactive rollouts.
- Agent input is DP's 32 agents with at most 10 pedestrians and cyclists; PDM checks every agent.
- Raw poses, not LQR-tracked states; the ego token carries no speed.
- Labels come from PDM+SL-driven rollouts, so the verifier trains on states PDM+SL reaches, not its own.
