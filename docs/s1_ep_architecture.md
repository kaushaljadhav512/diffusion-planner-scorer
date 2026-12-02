# S1-EP

S1-EP is S1 retrained on a CLS-style target. It is the base of the final learned selector, `ps_safety`, which keeps
this target and adds per-step collision and TTC labels ([verifier_architecture.md](verifier_architecture.md)).

The target is PDM+SL's constant-velocity labels for every metric except progress, which is scored against the ego's own constant-velocity progress (E) using progress computed exactly from the plan.
The network only learns safety, TTC, speed limit and comfort. Model details: [verifier_architecture.md](verifier_architecture.md).

![S1-EP scoring per planning step: learned and computed paths](s1_ep_architecture_overview.png)

## Target

For each candidate k:

- **Progress** = min(1, max(rawₖ, 2 m) / max(E, 2 m)), and 0 if rawₖ < −2 m.
- **Making progress** = 1 if that ratio is at least 0.2, else 0, as a multiplier.
- **Score** = collision × drivable × direction × making progress × (5 · progress + 5 · TTC + 4 · speed limit + 2 ·
  comfort) / 16, every metric except progress from `metrics_cv`.

|  | S1 | S1-EP |
| --- | --- | --- |
| Progress reference | best of the 16 candidates | E = ego speed × 4 s |
| Progress gated by safety | yes | no |
| Raw progress | learned head | computed from the plan |
| Making-progress multiplier | no | yes |

Going faster than E earns nothing, so safety, TTC and comfort decide among candidates that keep up with E. This is
`pdm_sl_ep`'s scoring with both privileged inputs removed (constant-velocity forecasts, the ego's own speed instead of
the human's logged progress).

## Computed quantities

Computed by the same code in training and closed loop.

| Quantity | How | Training source | Closed-loop source |
| --- | --- | --- | --- |
| rawₖ | chain DP's route lanes into one centerline from the lane under ego, project the current pose and the 40th planned pose, take the arc-length difference, clip at 0 (`route_progress.py`) | label sample's route lanes and candidates | planner inputs and candidates |
| E | simulated ego's longitudinal speed (≥ 0) × 4 s | sidecar `~/nuplan/labels/train-labels-2k-epcv` (from the label run's simulation logs) | current ego state |

rawₖ matches PDM's LQR-tracked raw progress to 0.77 m mean error, 0.31 m median. The ego speed must come from the
simulation logs: the label files hold DP's zeroed ego state, and `train-labels-2k-ego` holds the human's logged speed,
not the simulated ego's.

## Model changes

S1's network is unchanged (`--progress-mode ep_cv`, `apply_progress_mode` in `train.py`):

- The progress output is overwritten with logit(ratio) from rawₖ and E in training, validation and closed loop; its BCE
  term has no gradient, and `--progress-weight 0` turns off the raw-progress regression.
- The listwise ranking loss compares predicted and target scores, both times the making-progress gate.
- Closed loop: selector `verifier_ep_cv` with `VERIFIER_RAW=computed`; ties go to the lowest index.

## Results

Closed loop, Test14-hard-100, non-reactive, K = 16, noise 1.5, verifier seed = sampling seed (2026-11-28, 300 of 300
simulations successful):

| Selector | Seed 0 | Seed 1 | Seed 2 | CLS (mean ± sd) |
| --- | --- | --- | --- | --- |
| S1 | 77.23 | 74.56 | 75.00 | 75.60 ± 1.43 |
| S1, E applied at inference only | 76.07 | 75.90 | 74.62 | 75.53 ± 0.79 |
| **S1-EP** | 78.11 | 77.56 | 74.85 | **76.84 ± 1.75** |
| `pdm_sl` | 78.96 | 77.96 | 78.64 | 78.52 ± 0.51 |
| `pdm_sl_ep_cv` (rule-based, same target) | 79.47 | 79.54 | 78.51 | 79.17 ± 0.58 |

| 3-seed means | Collision-free | TTC | Making progress | Route progress | Comfort |
| --- | --- | --- | --- | --- | --- |
| S1 | 87.0% | 77.7% | 98.7% | 93.1% | 87.7% |
| **S1-EP** | 87.8% | 77.3% | 98.0% | 89.6% | **94.7%** |
| `pdm_sl` | 89.5% | 78.7% | 99.3% | 93.3% | 93.3% |

- +1.24 over S1, paired by seed (+0.88, +3.00, −0.15), within seed noise; +1.31 over applying E at inference only,
  positive in every seed, so retraining matters.
- The gain is comfort (+7.0 points). Collisions and TTC barely move: the target removes the speed pull but does not
  sharpen collision ranking. Route progress stays 3.5 points below S1. A floor on E for a stopped ego was tested
  rule-based afterwards and did not help, so E = 0 at standstill is not the main cause.
- Offline: validation regret against the new target 0.0196 ± 0.0009, top-1 0.891, drivable pair accuracy 0.667; best
  epochs 7–15 of 30, so later epochs overfit. Not comparable with S1's regret (different target).

What came next: per-step collision and TTC labels on top of S1-EP gave `ps_safety` (77.45 ± 1.96 on hard-100;
76.26 ± 0.53 on the full Test14-hard), the final learned selector ([run_status.md](run_status.md)).

## Reproduce

Code is on `main` (merged from `true-e-ceiling`). `scripts/batches/run_s1_ep_cv.sh` ran the steps below in sequence
on aegis, from `~/IDL_project/dps-true-e`; runs are in `runs/s1_ep_cv/seed<s>` there.

```bash
# 1. sidecar: ego speed and computed progress for all 59,760 label samples (~15 min, CPU)
python scripts/make_epcv_sidecar.py --labels ~/nuplan/labels/train-labels-2k \
  --simlog $NUPLAN_EXP_ROOT/exp/simulation/closed_loop_nonreactive_agents/dp_k16_label_noise1.5/train-labels-2k/<timestamp>/simulation_log \
  --out ~/nuplan/labels/train-labels-2k-epcv --workers 8
# 2. train, seeds 0-2 (~2.3 h each)
python -m diffusion_planner.scorer.train --data ~/nuplan/labels/train-labels-2k --labels cv --split-seed 0 \
  --arch timestep --epochs 30 --step-lane scalars --progress-mode ep_cv --sidecar ~/nuplan/labels/train-labels-2k-epcv \
  --progress-weight 0 --seed <s> --out runs/s1_ep_cv/seed<s>
# 3. closed loop per seed
K=16 NOISE=1.5 SEED=<s> SELECTOR=verifier_ep_cv VERIFIER_TAG=s1ep VERIFIER_RAW=computed \
  VERIFIER_CKPT=runs/s1_ep_cv/seed<s>/best.pt bash scripts/run_sim.sh dp_k test14-hard-100 nr
```
