# Future directions

The experiment plan and the findings it rests on. Results tables live in [run_status.md](run_status.md); the model is
in [verifier_architecture.md](verifier_architecture.md).

Starting point (2026-11-28): S1-EP is the best learned scorer at 76.84 CLS, 1.68 below PDM+SL (78.52). Its gap is
collisions and TTC (collision-free 87.8% vs 89.5%, TTC 77.3% vs 78.7%) and route progress (89.6% vs 93.3%). Every
direction is judged by closed-loop CLS on Test14-hard-100 (non-reactive, 3 seeds), with collision pair accuracy on
mixed samples as the offline guide.

## Plan

**1. A stronger collision signal (in progress, branch `per-step-labels`).** Collision and TTC are supervised with one
bit per candidate, so the model must work out which step caused a failure and learns scene-level risk instead.

- Per-step labels: `PerStepPDMScorer` records PDM's per-step collision and TTC events; `scripts/make_step_sidecar.py`
  replays the label run's simulation logs into a sidecar and checks each sample's steps reduce to its `metrics_cv`.
  `train.py --step-weight / --step-metrics / --step-pos-weight` adds a per-step loss on the step logits; validation
  logs per-step AUROC / AP and collision / TTC pair accuracy on mixed samples.
- Within-scene pairwise loss on collision: push every collision-free candidate's score above every colliding one's in
  the same scene. Needs no new labels; targets the 0.25 pair accuracy measured in `e94b99e48b355de6`.

**2. Per-step agent features.** At each of the 41 steps, forecast agents at constant velocity and add exact values to
that step's token, as S1's lane values do for lanes: the gap from ego's box to the nearest vehicle and to the nearest
pedestrian or cyclist, plus a time-to-collision estimate; optionally the nearest n = 8 agents (relative pose,
velocity, size, type) through a small MLP and max-pool. Built from DP's 32 agents first; the full fix needs a larger
agent pool saved at label time (for example 64 agents, no pedestrian cap), since the 10-pedestrian cap hid the
pedestrian in `159942fd13675580`.

**3. Route progress for a stopped ego.** With E = ego speed × 4 s, a stopped ego has E = 0, every candidate ties on
progress and nothing rewards moving off. Try a minimum E (for example the lower of the candidates' median progress and
speed limit × 4 s).

**4. Scale-out of the winner.** Full Test14-hard (272 scenarios) and reactive agents. Speed is measured: S1-EP selects
in 7.7 ms per step against PDM+SL's 30.6 ms at K = 16 ([run_status.md](run_status.md), "Speed"); passing the sampler's
encoding (−2.2 ms) and faster lane features (11 ms of 15.5 at K = 64) would widen that.

Each training run is 3 seeds of about 2.3 h on aegis, followed by 3 closed-loop runs.

## Speed experiments

S1-EP selects in 7.7 ms per step at K = 16, against PDM+SL's 30.6 ms ([run_status.md](run_status.md), "Speed").
Most of that is around the network, not in it:

| Piece (K = 16) | w5 | w6 | S1 | S1-EP |
| --- | --- | --- | --- | --- |
| DP scene encoder, run a second time inside the verifier | 2.2 | 2.2 | 2.2 | 2.2 |
| Verifier network (route encoder, decoder, heads) | 1.1 | 1.5 | 1.4 | 1.4 |
| Per-step lane features | — | — | 2.9 | 2.9 |
| Route progress (NumPy, CPU) | — | — | — | 0.7 |
| Selection in closed loop (single worker) | — | 4.2 | 6.9 | 7.7 |

ms per step (`results/runtime_selectors_micro.csv`, `results/runtime_selectors_sim.csv`; w5 only as an untrained
benchmark). The lane features grow with K (1.5 / 2.9 / 11.2 ms at K = 4 / 16 / 64); the network and encoder barely do.
The lane features cost 2.7 ms for no closed-loop gain so far (w6 75.52, S1 75.60; drivable compliance 94.0% vs
94.3%), while S1-EP's +1.24 CLS came from the progress target, which costs 0.8 ms.

Experiments, in order of payoff. 1–4 leave the picks unchanged (except the raster option), so they need only a re-timing
(`scripts/batches/run_timing.sh`, `scripts/bench_selectors.py`), not new closed-loop runs.

| # | Experiment | Expected saving at K = 16 | Changes picks? | Decided by |
| --- | --- | --- | --- | --- |
| 1 | Reuse the sampler's encoding: `sampling.py` already computes it and `Verifier.forward` takes `encoding=`; pass it through `SelectionContext` to `VerifierSelector` (check both encoders hold the same weights) | −2.2 ms | no | same picks on a probe run; select ms |
| 2 | Cheaper lane features: `step_lane_features` tests every point against all 70 lanes (≈2,600 corners × 70 lanes × 40 edges at K = 16, memory-bound). (a) prune to lanes near the plans' bounding box; (b) `torch.compile` to fuse the elementwise ops; (c) a per-scene signed-distance raster sampled at the corners (about ±0.1 m, needs retraining) | 2.9 → about 0.5–1 ms; 11 → about 2 ms at K = 64 | (a), (b) no; (c) yes | identical features on cached scenes for (a), (b); select ms at K = 16 and 64 |
| 3 | Route progress on the GPU: a batched torch `route_progress` instead of the NumPy loop and its GPU→CPU copy | −0.5 to 0.7 ms | no | equal progress values; select ms |
| 4 | CUDA graphs or `torch.compile(mode="reduce-overhead")` for the network: at B = 1 its time is mostly kernel launches | 1.5 → under 0.5 ms (likely) | no | select ms |
| 5 | w6-EP: w6 trained with `--progress-mode ep_cv` (S1-EP's target) and no lane features | about 2 ms total after 1, 3, 4 | yes | closed-loop CLS against S1-EP (76.84), 3 seeds; about 7 h on aegis, no new labels |

With 1–4, S1-EP would select in about 3 ms per step (estimate, unmeasured), about 10× faster than PDM+SL. Experiment 5
says whether the lane features are worth keeping at all; if w6-EP matches S1-EP, drop them, which also removes the
part of the cost that grows with K.

## What we know

**Progress definition is the headroom above PDM+SL.** Scoring progress against the human's logged progress (E),
min(1, max(raw, 2 m) / max(E, 2 m)) with a making-progress gate at 0.2, gives 79.83 CLS (`pdm_sl_ep`), +1.31 over
PDM+SL; logged agent futures add only 0.31 more (`oracle_ep` 80.14). The gain is TTC and comfort, not distance:
capping progress at E removes the reward for faster, riskier plans. Of the estimates available at test time,
constant velocity recovers half (79.17); constant acceleration (78.16) and DP's own plan (77.83) are worse than none,
likely because estimates that run high bring the speed reward back.

**A learned E predictor is hard and may not be needed.** The human's progress is not a function of the ego's state once
the ego drifts from the log, and the costly cases (starts, stops, yield-or-go) are bimodal. E only needs not to be too
high; too low only creates ties that safety decides.

**Raw progress can be computed.** Projecting the 40th planned pose onto a centerline chained from DP's route lanes
(`route_progress.py`) matches PDM's LQR-tracked raw progress to 0.77 m mean error (within-scene rank correlation
0.965). S1-EP uses it; S1's learned raw progress is not a hidden safety signal.

**Which metrics matter for selection** (w6, one metric replaced by its cv label, 3 seeds):

| Metric replaced by its label | Share of w6 regret removed |
| --- | --- |
| Drivable area | 41% |
| TTC | 32% |
| No at-fault collision | 24% |
| Progress (true metres), speed limit, comfort, driving direction | 0–2% each |
| All three multipliers | 70% |

With true labels for all 7 metrics, `combined_score` reproduces PDM+SL's pick in 59,734 of 59,760 samples (the rest
are near-ties).

**Drivable area is lane geometry, not car parks.** Replaying PDM's drivable test on all labels
(`scripts/check_carpark_drivable.py`): car parks rescue 0.5% of candidates and decide 67 of the 2,875 samples with mixed
drivable labels. An analytic check on DP's 70 input lanes agrees with the label on 98.8% of candidates (4.5%
disagreement on mixed samples). S1's per-step signed corner distances (drivable pair accuracy 0.57 → 0.66) are the
cheap version of that check.

**Dropped input slots are not the collision problem in general:** dropped agents and objects explain 0.37% of
samples' collision or TTC failures. The pedestrian cap mattered in one of the two decisive scenes.

## Backlog (untested ideas)

Lower priority than the plan; listed so they are not lost.

| Idea | Targets | Note |
| --- | --- | --- |
| Readout fixes: step-head bias init near −8; driving direction as a soft longest-stretch distance (2 m / 6 m); comfort as any-step with yaw rate and jerk features; progress-when-stopped as `(safe > 0)` | calibration, direction, comfort | small code change, one 3-seed run |
| Classifier loss (w7) as an auxiliary term | top-1 | w7 had the best top-1 (0.848) |
| Ranking temperature 0.01 / 0.05 | near-ties | one seed |
| Dense per-step drivable labels, analytic pretraining (`analytic-pretrain` pilots A1, A2) | drivable area | check the pilot results first |
| Local lane attention: per-step attention to the k ≈ 8 nearest lanes with keys from relative geometry, then global attention to agents | drivable area, direction, speed limit | S1's lane values may already capture most of it |
| Cross-candidate layer after the per-step layers | within-scene contrast | the pairwise loss attacks the same problem more cheaply |
| Geometric attention bias (learned function of step-to-token distance) | collision, drivable area | |
| Ablations: no self-attention, no ego token, 3 heads of 64 | model size | |
| Real ego dynamics or LQR-tracked states as step features | TTC, comfort | needs re-extraction or PDM's tracker per candidate |
| Car-park polygons | drivable area | low value per the car-park check |
| Analytic drivable area at inference, learned for the rest | drivable area | check runtime against the speed budget |

## Open questions

- Should the best epoch be picked on a split other than the one reported on?
- Is offline regret worth reporting at all, given it has misled twice, or only collision pair accuracy?
- How much shared aegis GPU time is available for the 3-seed runs?
