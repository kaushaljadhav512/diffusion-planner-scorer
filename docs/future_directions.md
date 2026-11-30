# Future directions

The experiment plan and the findings it rests on. Results tables live in [run_status.md](run_status.md); the model is
in [verifier_architecture.md](verifier_architecture.md).

Updated 2026-11-30. Per-step collision and TTC labels (`ps_safety`) lift S1-EP to 77.45 CLS over 3 seeds, +0.61 and
not significant; it has the best TTC so far (79.7%, above PDM+SL's 78.7%). Scale-out (direction 5) is done: on the
full Test14-hard, non-reactive, `ps_safety` scores 76.26 against PDM+SL's 75.90 and vanilla's 75.16, but with reactive
agents it trails PDM+SL by 2–4 CLS. Minimum E (direction 3) gave no gain and is closed. Starting point: S1-EP at 76.84, 1.68 below PDM+SL (78.52). Its gap
is collisions and TTC (collision-free 87.8% vs 89.5%, TTC 77.3% vs 78.7%) and route progress (89.6% vs 93.3%). Every
direction is judged by closed-loop CLS on Test14-hard-100 (non-reactive, 3 seeds). Offline, the guide is collision and
TTC pair accuracy on mixed validation samples (S1-EP seed 0: 0.752 on 240 collision samples, 0.794 on 417 TTC
samples).

## Plan

| # | Direction | Status | Needs new labels |
| --- | --- | --- | --- |
| 1 | Per-step PDM labels (E0–E6) | E0–E5 done: `ps_safety` 77.45, not significant over S1-EP; E6 coded, not queued (grouped step heads, pairwise collision loss) | no (sidecar built) |
| 2 | Per-step agent features | designed, not started; after E-series | first version no; full version yes |
| 3 | Minimum E for a stopped ego | done, no gain (78.93 / 78.94 vs 79.17); closed | no |
| 4 | K ablation (number of candidates) | not started; first part needs no training | no |
| 5 | Scale-out of the winner | done for `ps_safety`: full NR 76.26 (best), reactive 2–4 below PDM+SL | no |
| 6 | Reactive-agent labels | proposed, from direction 5 | yes |

Each training run is about 2.3 h on aegis per seed, followed by closed-loop runs. Ask before every GPU run on aegis.

## 1. Per-step PDM labels (running)

Collision and TTC are supervised with one bit per candidate, so the model must work out which step caused a failure
and learns scene-level risk instead. PDM's scorer already computes each failure per step before reducing it to one
number, so the labels can be recovered exactly.

- **Labels:** a `[K, 41]` array per metric (collision, drivable area, driving direction at 2 m / 6 m, TTC, overspeed)
  on PDM's LQR-tracked states with constant-velocity forecasts, the same source as `metrics_cv`.
  `PerStepPDMScorer` (`pdm_scoring.py`) records them; `scripts/make_step_sidecar.py` replays the label run's
  simulation logs into `~/nuplan/labels/train-labels-2k-step` and checks each sample reduces to its `metrics_cv`.
- **Training:** per-step BCE on `step_head`'s logits (`train.py --step-weight / --step-metrics / --step-pos-weight`)
  beside the candidate BCE and ranking loss, and a temperature on the smooth max over steps (`--agg-tau`). Validation
  logs per-step AUROC / AP and collision / TTC pair accuracy on mixed samples.
- **Code:** branch `per-step-labels`, worktree `~/IDL_project/dps-per-step` on aegis; batch script
  `scripts/batches/run_per_step_e3.sh`.

| Step | What | Status (2026-11-28 19:20) | Passes if |
| --- | --- | --- | --- |
| E0 | Replay a few scenarios | done | reduction matches `metrics_cv` |
| E1 | Full sidecar, 59,760 samples | done: 59,760 of 59,760 match | mismatches < 0.5% |
| E2 | Stats: positive rates, `pos_weight`, agents missing from DP's input | done (`runs/e2_step_stats.json`) | sets `pos_weight` |
| E3 | Offline screen, seed 0, 6 runs | done; results in [run_status.md](run_status.md) | beats S1-EP seed 0 on collision pair accuracy, regret ≤ 0.0197 |
| E4 | Closed loop, seed 0, top 3 E3 runs | done: `ps_safety` 79.64 passes; `ps_main` 75.61 and `ps_w03` 75.47 fail | CLS above S1-EP seed 0 (78.11), or collision-free up at equal CLS |
| E5 | Winner, seeds 1–2, closed loop for all 3 | done: `ps_safety` 77.45 ± 1.96, +0.61 over S1-EP; **fails** | 3-seed mean above 76.84 by more than ~1.5 |
| E6 | Grouped step heads and a pairwise collision loss on `ps_safety` (plan below) | planned | 3-seed CLS ≥ 78.52, or collision-free ≥ 89.5% at CLS ≥ 77.45 |

E3 runs, all on S1-EP's settings (`--progress-mode ep_cv --progress-weight 0 --step-lane scalars`) with
`--speed-skip-current` and `--step-pos-weight 9.8 5.3 10.8 6.2` (√(neg / pos) per failure metric, from E2):

| Run | `--agg-tau` | `--step-weight` | `--step-metrics` | Tests | State |
| --- | --- | --- | --- | --- | --- |
| `ps_tau` | 0.2 | 0 | — | the aggregation change alone | done; lost to S1-EP |
| `ps_main` | 0.2 | 1 | all five | the main hypothesis | done; closed loop 75.61 |
| `ps_main_tau1` | 1 | 1 | all five | the step loss alone (added after `ps_tau` lost) | done |
| `ps_w03` | 0.2 | 0.3 | all five | lighter step weight | done; closed loop 75.47 |
| `ps_w3` | 0.2 | 3 | all five | heavier step weight | done; regret too high |
| `ps_safety` | 0.2 | 1 | collision, TTC | whether the gain is collisions alone | done; closed loop **79.64** (3 seeds 77.45) |
| `ps_safety_tau1` | 1 | 1 | collision, TTC | whether `ps_safety` needs τ = 0.2 (added after E5) | done; closed loop 75.91: it does |

Results are in [run_status.md](run_status.md). `ps_safety` won E4 (79.64 on seed 0) but averaged 77.45 over 3 seeds,
+0.61 over S1-EP and inside seed noise, so it fails E5. It still moved the targeted metrics (collision-free +0.7,
TTC +2.4 over S1-EP), and τ = 0.2 matters: at τ = 1 the same run scored 75.91 on seed 0. Two lessons:

- A per-step loss on all five metrics hurts collision ranking (`ps_main` 75.61 on seed 0). All five per-step outputs
  come from one shared linear layer over shared step vectors; drivable-area steps are 3.5× as frequent as collision
  steps and much easier (per-step AUROC 0.98 vs 0.90), a plausible but untested reason.
- Offline numbers misranked closed loop again (`ps_w03`: best regret, 75.47 CLS), so the top 2–3 screened runs go to
  closed loop rather than the offline winner alone.

### E6: the last point on collisions (planned)

Goal: close `ps_safety`'s collision gap to `pdm_sl` (collision-free 88.5% vs 89.5%, 3-seed means) and with it the
CLS gap (77.45 vs 78.52). Two changes, each tested alone, then combined. Both build on `ps_safety`'s flags
(`--agg-tau 0.2 --speed-skip-current --step-pos-weight 9.8 5.3 10.8 6.2 --step-weight 1`).

**Step 0: collision audit (CPU, about 1 h, no training).** From the score files of `ps_safety` and `pdm_sl` (3 seeds,
Test14-hard-100): the scenarios where `ps_safety` has an at-fault collision and `pdm_sl` does not, by agent type
(vehicle, pedestrian or cyclist, object) and scenario type. For the worst few, rerun `ps_safety` seed 0 with simulation
logs (8 min) and check whether the colliding agent is in DP's input (`scripts/diag/diag_collision.py`). If most of the
remaining collisions involve agents outside the input, neither change below can fix them, and the larger agent pool
(direction 2) comes first.

**A. Separate per-step output layers per metric group** (`--step-heads grouped`; default `shared` keeps old
checkpoints loading).

- Today one `Linear(192 → 5)` gives all five per-step logits. Grouped: an agent MLP `192 → 192 → 2` (collision, TTC)
  and a road MLP `192 → 192 → 3` (drivable area, direction, speed limit), about 75 k parameters more. Outputs are
  reassembled in the current column order, so `step_loss`, the smooth max and the readouts are unchanged.
- Tests the explanation for `ps_main`'s drop: if per-step drivable labels hurt collision ranking through the shared
  output layer, the grouped all-metrics run should keep `ps_safety`'s collision ranking and `ps_main`'s drivable one.
- If it does not, the next step is a last decoder layer per group with cross-attention masked to agent and object
  tokens (agent group) or lane and route tokens (road group).

**B. Within-scene pairwise collision loss** (`--pair-weight w --pair-metrics collision [ttc]`).

- On each candidate's collision failure logit f (the τ = 0.2 smooth max over steps). In every sample, for each pair
  where candidate i has a worse `metrics_cv` collision label than j (0 agent, 0.5 object, 1 none):
  loss = softplus(f_j − f_i), averaged over pairs, then over samples with at least one pair (about 4% of samples:
  240 of 5,970 in validation).
- Targets the measured failure directly: S1 rated colliding and safe candidates alike (pair accuracy 0.25 in
  `e94b99e48b355de6`). The listwise ranking loss does not, since collision is one factor in the combined score.
- A step-level variant (the logit at the first collision step) only if the candidate-level one helps.

**Checkpoint choice.** Training also saves `best_pair.pt`, the epoch with the best collision + TTC pair accuracy, next
to `best.pt` (lowest regret): the two disagreed in every E3 run.

**Runs, seed 0** (about 2.2 h of training each):

| Run | Change from `ps_safety` | Tests |
| --- | --- | --- |
| `g_safety` | grouped step heads | whether separation alone helps |
| `g_all` | grouped step heads, per-step loss on all five metrics | whether it removes `ps_main`'s drop |
| `p_coll1` | pairwise collision loss, weight 1 | the loss |
| `p_coll3` | pairwise collision loss, weight 3 | a stronger push |
| `p_both1` | pairwise loss on collision and TTC, weight 1 | TTC too |
| `gp` | best G + best P | whether they add; queued after the screen |

**Evaluation.** Closed loop is cheap (8 min) next to training (2.2 h), so every run goes to closed loop instead of
being screened offline, which misranked closed loop three times.

- Each seed-0 checkpoint (`best.pt`) runs at sampling seeds 0, 1 and 2, and `best_pair.pt` at sampling seed 0. The
  mean over sampling seeds separates the checkpoint from sampling luck.
- `ps_safety` seed 0 also runs at sampling seeds 1 and 2, as the baseline on the same measure.
- Screen gate: mean CLS over the 3 sampling seeds above `ps_safety`'s, with collision-free not lower.
- The top 2 then train seeds 1 and 2 for the standard 3-seed result (verifier seed = sampling seed).
- Final gate: 3-seed mean CLS at or above `pdm_sl`'s 78.52, or collision-free at or above 89.5% with CLS not below
  `ps_safety`'s 77.45.

**Cost.** Screen: 5 trainings (about 11 h) plus 22 closed-loop runs (about 3 h). Then 2 winners × 2 seeds
(about 9 h) plus their closed loop. About 1.5 days of aegis GPU time. Code: `model.py` (grouped heads), `train.py`
(pair loss, `best_pair.pt`), a batch script like `run_per_step_e3.sh`; unit tests for the column order and for the
pair loss on a hand-built sample.

**Phase 2 extras, after E6:** margin heads (per-step gap to the nearest agent ahead and time to collision, from the
TTC offset label, smooth L1).

## 2. Per-step agent features (next, after the E-series)

S1's 14 lane values per step lifted drivable pair accuracy from 0.57 to 0.66, but step tokens carry nothing exact
about agents: a conflict is judged only through cross-attention to DP's pooled agent tokens. In
`e94b99e48b355de6` the pedestrian is in the input and the conflict is within 4 s on 50 of 59 steps, yet S1 rates the
colliding plan as safe as the others. The fix is the agent version of the lane values: exact per-step geometry
computed without gradient and added to each step token.

**Geometry.** At each of the 41 steps:

- Ego's box: the plan's pose (x, y, cos, sin) with the real ego footprint (`HALF_LENGTH`, `HALF_WIDTH` in
  `analytic_metrics.py`), as `lane_features.py` uses.
- Each agent's box: the latest frame of `neighbor_agents_past` (pose, vx, vy, width, length, type) moved forward at
  constant velocity, the same forecast PDM uses for `metrics_cv`. Static objects stay in place.
- Everything in ego's frame at that step, like the lane values.

**Tier 1: per-step summary values (build first, about 15 values per step).**

| Feature | Why |
| --- | --- |
| Signed box-to-box gap to the nearest vehicle, nearest pedestrian or cyclist, and nearest static object (negative = overlap) | PDM's per-step collision test, split by class: S1's extra losses are pedestrians |
| Overlap flag per class | the per-step collision label under constant velocity |
| TTC probe: gap from ego's box pushed 0.3, 0.6 and 0.9 s ahead along its heading at the step's speed | PDM's TTC rule; TTC is 32% of w6's regret |
| Closing speed to the nearest agent (relative velocity along the line between the boxes, > 0 approaching) | separates "close and converging" from "close and moving apart" |
| Nearest agent's bearing (ahead or behind) and relative heading (cos, sin) | PDM's at-fault rules depend on them: a rear-end hit by another car is not ego's fault |
| Nearest agent stopped (speed below a threshold) | hitting a stopped track is always at fault |
| Pedestrian time gap: time ego reaches the pedestrian's crossing point minus the time the pedestrian does | targets `waiting_for_pedestrian_to_cross`; flags a conflict even when constant-velocity boxes just miss |

- Encoding: clip gaps to about [−2, 20] m, feed them raw-clipped or as 1 / (1 + gap); a class with no agent gets a
  sentinel value plus a mask bit.
- Implementation: `step_agent_features()` beside `step_lane_features()`, a flag such as `--step-agents scalars`, and
  the values concatenated to the 9 kinematic features (plus 14 lane values) before `step_proj`.

**Tier 2: the nearest-n agent set (only if tier 1 plateaus).** Per step, the nearest n = 8 agents with relative
position, relative velocity, relative heading, size, type, gap and closing speed, through a small MLP and max-pool.
S2 showed that a heavier per-step encoder (36 lane segments) can cost more without beating plain values.

**Cheap extra: geometric attention bias.** The step-to-agent gaps are already computed for tier 1, so add −α · gap
(α learned per head) to the cross-attention logits from each step to each agent token, so a step attends to the
agents near it at that time.

**Before training.**

1. Agreement check (CPU, no training): run the tier-1 overlap and TTC probes as an analytic selector on the existing
   labels and measure agreement with `metrics_cv` per candidate and, with the E1 sidecar, per step. This mirrors the
   analytic drivable check (98.8% agreement). Low agreement points to LQR tracking or the fault rules, not to the
   features.
2. Agent pool. DP's input holds 32 agents with pedestrians and cyclists capped at the nearest 10. E2 measured how
   often the colliding agent is missing from it: vehicles 0.4% (159 of 38,082 colliding candidates), pedestrians
   15% (447 of 3,015), generic objects 35% (624 of 1,792). A first version on DP's 32 agents tests the idea; the full
   fix saves a larger pool at label time (for example 64 agents, no pedestrian cap), which needs a label
   regeneration (about 2.5 h GPU plus the sidecars).
3. Cost. 16 × 41 × 32 box distances is small on the GPU, but the lane values already take 11.2 ms of 15.5 at
   K = 64. Batch the agent values from the start and time them with `scripts/bench_selectors.py`.

**Gates.** Same as the E-series: seed-0 offline screen against the E5 winner (or S1-EP) on collision and TTC pair
accuracy, then closed loop seed 0, then 3 seeds. Also rerun the probe on the two pedestrian scenes
(`scripts/diag/probe_selector.py`) to see whether the colliding plans now score lower.

## 3. Minimum E for a stopped ego

With E = ego speed × 4 s, a stopped ego has E = 0, every candidate ties on progress and nothing rewards moving off
(route progress: S1-EP 89.6% vs PDM+SL 93.3%). Try a floor such as the lower of the candidates' median progress and
speed limit × 4 s. Test it rule-based first (`pdm_sl_ep_cv` with the floor, one closed-loop batch, no training), then
retrain S1-EP if it helps. Independent of directions 1 and 2, so it can run beside them.

**Result (2026-11-30, closed).** Two floors on `pdm_sl_ep_cv`, Test14-hard-100, NR, 3 seeds (branch `min-e`,
`ESTIMATES` `cv_med` and `cv_floor` in `selectors.py`): E ≥ median progress 78.93 ± 0.53; E ≥ min(median, speed
limit × 4 s) 78.94 ± 0.53; no floor 79.17 ± 0.58. The two floors agree seed by seed to 0.01, so the speed-limit cap
almost never binds, and route progress is unchanged (93.1% vs 93.3%). The stopped-ego case is not what holds route
progress back; no retraining.

## 4. K ablation: number of candidates

Every CLS so far is at K = 16. Only runtime has been measured at other K (S1-EP selects in 6.6 / 7.7 / 16.8 ms at
K = 4 / 16 / 64 against PDM+SL's 16.8 / 30.6 / 88.3), so the speed argument rests on a K at which accuracy is untested.
The ablation answers three questions:

- Does CLS keep growing with K? More samples give more chances of a good plan, but PDM+SL's own gain may saturate.
- Does a learned scorer degrade with K faster than PDM+SL? With more candidates, an imperfect scorer has more chances
  to rank a bad plan first (a winner's-curse effect), so its gap to PDM+SL may widen with K.
- Which is better at equal selection time? For example S1-EP at K = 64 (16.8 ms) against PDM+SL at K = 4 (16.8 ms) or
  K = 16 (30.6 ms).

**Steps, cheapest first.**

1. Offline, no GPU sims: on the validation labels, subsample k of the 16 candidates (k = 2, 4, 8, 16, many random
   subsets per sample) and report regret and top-1 of S1-EP, PDM+SL and random against k. Minutes; shows how pick
   quality scales up to 16.
2. Closed loop, no retraining: `first`, `pdm_sl` and S1-EP at K ∈ {4, 8, 32, 64}, noise 1.5, NR, Test14-hard-100,
   3 seeds (`K=<k> bash scripts/run_sim.sh ...`; K = 16 exists). S1-EP needs no retraining: candidates are scored
   independently (folded into the batch) and its progress target uses E, not the best of the K. That is 36 runs.
3. Training K, only if step 2 shows a K effect: train with k < 16 candidates per sample by subsampling the existing
   labels, to see whether the ranking loss depends on the training K. K > 16 needs new labels.

Notes: sampling cost is nearly flat in K (25.5 → 30.2 ms from K = 4 to 64); noise stays at 1.5, since spread per
candidate does not depend on K; report CLS against selection ms per step as one curve per selector.

## 5. Scale-out of the winner

**Result (2026-11-30)** for `ps_safety`, 3 seeds (tables in [run_status.md](run_status.md), "Scale-out"): full
Test14-hard NR 76.26 ± 0.53 (PDM+SL 75.90, vanilla 75.16); full R 69.82 ± 0.91 (PDM+SL 71.95, vanilla 68.73);
hard-100 R 69.84 ± 1.71 (PDM+SL 74.18, vanilla 70.66). The non-reactive gain holds on the larger split; the reactive
gap is mostly making progress and route progress, which points at the non-reactive labels (direction 6).

Full Test14-hard (272 scenarios) and reactive agents. Speed is measured: S1-EP selects in 7.7 ms per step against
PDM+SL's 30.6 ms at K = 16 ([run_status.md](run_status.md), "Speed"). Passing the sampler's encoding to the selector
(−2.2 ms) and batching the lane features (11 ms of 15.5 at K = 64) would widen that.

## 6. Reactive-agent labels (proposed)

The verifier's labels come from PDM rollouts with non-reactive agents (logged futures), so it learns that agents do
not yield. With reactive agents it under-commits: making progress 92.4% vs PDM+SL's 94.9% on the full split. Options,
cheapest first: (a) relabel a subset of training scenes with reactive (IDM) agents in the PDM rollout and fine-tune
`ps_safety`; (b) train on both label sets with the challenge type as an input flag; (c) full relabel. Gate: reactive
CLS on Test14-hard-100 at least `pdm_sl`'s 74.18 without losing more than 0.5 non-reactive.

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

**Per-step labels are exact and rare.** The replay reproduces `metrics_cv` on all 59,760 samples. Positive rates per
step: collision 1.0%, drivable area 3.5%, driving direction 0.8%, TTC 2.5%, speed limit 5.7% (per candidate: 4.7%,
9.5%, 2.2%, 9.8%, 8.6%). Failures cluster late in the 4 s window.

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

**Missing agents matter for pedestrians and objects, not vehicles.** Dropped input slots explain 0.37% of samples'
collision or TTC failures overall, but 15% of pedestrian-collision candidates and 35% of generic-object-collision
candidates hit an agent outside DP's input (E2). The pedestrian cap mattered in one of the two decisive scenes
(`159942fd13675580`).

## Backlog (untested ideas)

Lower priority than the plan; listed so they are not lost.

| Idea | Targets | Note |
| --- | --- | --- |
| Strictly relative per-step features with self-attention only, no cross-attention to DP's scene (X1: S1-EP `--no-scene`; X2: + relative agent features; X3: both) | speed, what the scene tokens add | after the E-series; X2 overlaps with direction 2 |
| Readout fixes: step-head bias init near −8; driving direction as a soft longest-stretch distance (2 m / 6 m); comfort as any-step with yaw rate and jerk features; progress-when-stopped as `(safe > 0)` | calibration, direction, comfort | small code change, one 3-seed run |
| Classifier loss (w7) as an auxiliary term | top-1 | w7 had the best top-1 (0.848) |
| Ranking temperature 0.01 / 0.05 | near-ties | one seed |
| Local lane attention: per-step attention to the k ≈ 8 nearest lanes with keys from relative geometry | drivable area, direction, speed limit | S1's lane values may already capture most of it |
| Cross-candidate layer after the per-step layers | within-scene contrast | the pairwise loss attacks the same problem more cheaply |
| Ablations: no self-attention, no ego token, 3 heads of 64 | model size | |
| Real ego dynamics or LQR-tracked states as step features | TTC, comfort | needs re-extraction or PDM's tracker per candidate |
| Car-park polygons | drivable area | low value per the car-park check |
| Analytic drivable area at inference, learned for the rest | drivable area | check runtime against the speed budget |

## Open questions

- Should the best epoch be picked on a split other than the one reported on? E3 makes this sharper: the best-regret
  epoch is not the best collision-pair-accuracy epoch.
- Is offline regret worth reporting at all, given it has misled twice, or only collision pair accuracy?
- How much shared aegis GPU time is available for the 3-seed runs and the K ablation's 36 simulations?
