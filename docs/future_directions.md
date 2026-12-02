# Future directions

The experiment plan as it ended, and future work. The project concluded on 2026-12-01: directions 1 and 2 are done,
the two stretch directions were not started and are future work. Results tables live in [run_status.md](run_status.md);
the model is in [verifier_architecture.md](verifier_architecture.md).

Updated 2026-12-01. The best learned selector is `ps_safety` (S1-EP plus per-step collision and TTC labels; checkpoint
in `results/verifier/ps_safety/`). On the full Test14-hard (272 scenarios, K = 16, 3 seeds) it scores 76.26 ± 0.53
non-reactive, against PDM+SL's 75.90 and vanilla DP's 75.16, and 69.82 ± 0.91 reactive, against PDM+SL's 71.95. It
selects in 4.3 ms per step with fast inference (7.7 ms before) against PDM+SL's 30.6 ms.

The plan was two experiments and two stretch experiments.

| # | Direction | Kind | Status |
| --- | --- | --- | --- |
| 1 | Speed optimization | main | done: 1, 2a and 4 are the default (fast inference), 4.1 / 4.3 / 5.2 ms selection at K = 4 / 16 / 64 in closed loop (was 6.6 / 7.7 / 16.8), same picks; 2b and 3 removed; 5 (no lane features) and 2c (raster) closed |
| 2 | K ablation (number of candidates) | main | steps 2 and 3 done: `pdm_sl` 77.09 → 79.35 from K = 4 to 64, flat after 32; S1-EP falls to 75.27 at K = 64; `ps_safety` flat at about 77 (77.90 at K = 4, 76.97 at K = 64); with fast inference it is cheaper at every K than `pdm_sl` at K = 4 |
| 3 | Lane tokens in cross-attention | stretch | future work: attention diagnostic done, retraining ablation not started |
| 4 | Per-step agent scalars | stretch | future work: designed, not started |

Closed-loop CLS decides every direction; offline regret and pair accuracy have misranked closed loop three times.
Screen on Test14-hard-100 (non-reactive, seed 0), confirm with 3 seeds, and report final numbers on the full
Test14-hard. Ask before every GPU run on aegis.

## 1. Speed optimization

`ps_safety` has the same architecture and inference path as S1-EP, so S1-EP's breakdown applies. It selects in 7.7 ms
per step at K = 16, against PDM+SL's 30.6 ms ([run_status.md](run_status.md), "Speed"). Most of that is around the
network, not in it:

| Piece (K = 16) | ms per step |
| --- | --- |
| DP scene encoder, run a second time inside the verifier | 2.2 |
| Verifier network (route encoder, decoder, heads) | 1.4 |
| Per-step lane features | 2.9 |
| Route progress (NumPy, CPU) | 0.7 |
| Selection in closed loop (single worker) | 7.7 |

(`results/runtime_selectors_micro.csv`, `results/runtime_selectors_sim.csv`.) The lane features grow with K (1.5 /
2.9 / 11.2 ms at K = 4 / 16 / 64); the network and encoder barely do.

Experiments, in order of payoff. 1–4 leave the picks unchanged, except option 2c, so they need only a re-timing
(`scripts/batches/run_timing.sh`, `scripts/bench_selectors.py`), not new closed-loop runs.

| # | Experiment | Expected saving at K = 16 | Changes picks? | Decided by |
| --- | --- | --- | --- | --- |
| 1 | Reuse the sampler's encoding: `sampling.py` already computes it and `Verifier.forward` takes `encoding=`; pass it through `SelectionContext` to `VerifierSelector` | −2.2 ms | no | same picks on a probe run; select ms |
| 2 | Cheaper lane features: (a) test only lanes near the plans' bounding box instead of all 70; (b) `torch.compile` to fuse the elementwise ops; (c) a per-scene signed-distance raster sampled at the corners (about ±0.1 m, needs retraining) | 2.9 → about 0.5–1 ms; 11 → about 2 ms at K = 64 | (a), (b) no; (c) yes | identical features on cached scenes for (a), (b); select ms at K = 16 and 64 |
| 3 | Route progress on the GPU: a batched torch `route_progress` instead of the NumPy loop and its GPU→CPU copy | −0.5 to 0.7 ms | no | equal progress values; select ms |
| 4 | CUDA graphs or `torch.compile(mode="reduce-overhead")` for the network: at batch 1 its time is mostly kernel launches | 1.5 → under 0.5 ms (likely) | no | select ms |

With 1–4, `ps_safety` would select in about 3 ms per step (estimate, unmeasured), about 10× faster than PDM+SL.

**Status (2026-12-01).** 1, 2a and 4 are merged (method in [speed_experiments.md](speed_experiments.md), results in
[run_status.md](run_status.md), "Speed experiments 1–4"): 3.59 ms at K = 16 and 4.53 ms at K = 64 on cached scenes.
2b failed its correctness check and 3 gave no consistent gain; both were removed. 5 (no lane features) and 2c
(raster, needs retraining) are closed; 2c matched `ps_safety` but 2a already removes most of the K = 64 lane cost
without retraining. The clean closed-loop re-timing (2026-12-01, [run_status.md](run_status.md), "Speed: `ps_safety`
with fast inference") gives 4.07 / 4.27 / 5.24 ms at K = 4 / 16 / 64, from 6.6 / 7.7 / 16.8, with identical picks;
fast inference is now the default (`VERIFIER_FAST=0` for the plain path). The 36 ms per selection logged in the
reactive scale-out batch came from many workers sharing one GPU and is not a per-step cost.

## 2. K ablation: number of candidates

Every learned-selector CLS so far is at K = 16, but the speed argument compares selectors at equal selection time,
which means different K. Questions:

- Does CLS keep growing with K? PDM+SL's gain may saturate.
- Does a learned scorer degrade with K faster than PDM+SL? With more candidates, an imperfect scorer has more chances
  to rank a bad plan first (a winner's-curse effect).
- Which is better at equal selection time? The verifier selects in 6.6 / 7.7 / 16.8 ms at K = 4 / 16 / 64 (measured
  for S1-EP, same network as `ps_safety`), PDM+SL in 16.8 / 30.6 / 88.3 ms.

**Step 2 for `first` and `pdm_sl` (done).** Test14-hard-100, non-reactive, noise 1.5, 3 seeds:

| K | `first` | `pdm_sl` |
| --- | --- | --- |
| 4 | 74.95 ± 1.09 | 77.09 ± 0.30 |
| 8 | 75.18 ± 0.81 | 77.60 ± 0.76 |
| 16 | 75.13 ± 0.68 | 78.52 ± 0.51 |
| 32 | 74.89 ± 0.91 | 79.14 ± 0.67 |
| 64 | 75.32 ± 1.67 | 79.35 ± 0.09 |

`pdm_sl` gains up to about K = 32 and then flattens; the gain is in collisions and TTC. At equal selection time
(16.8 ms), `ps_safety` at K = 64 has to beat `pdm_sl` at K = 4 (77.09).

**Step 3 for S1-EP and `ps_safety` (done).** Neither learned selector gains from K: S1-EP falls to 75.27 at K = 64
(winner's curse) and `ps_safety` stays at about 77, with all K-to-K differences inside seed noise. At equal selection
time (16.8 ms), `ps_safety` at K = 64 ties `pdm_sl` at K = 4 (76.97 vs 77.09). Tables in
[run_status.md](run_status.md), "K ablation, step 3".

**Future work** (not done when the project concluded).

1. Report CLS against selection ms per step, one curve per selector, using the clean timings from direction 1.
2. Confirm the deciding points on the full Test14-hard (for example `ps_safety` at K = 64 against `pdm_sl` at K = 4
   and 16).
3. Optional, offline: subsample k of the 16 validation candidates (k = 2, 4, 8, 16) and report regret and top-1 of
   `ps_safety`, PDM+SL and random against k.

Sampling cost is nearly flat in K (25.5 → 30.2 ms from K = 4 to 64); noise stays at 1.5.

## 3. Stretch: lane tokens in cross-attention

Each step token cross-attends to 109 scene keys: 70 lane tokens, 32 agents, 5 static objects, the route and the ego.
The question is whether the 70 lane tokens are needed. Reasons to doubt it: the step tokens already carry 14 exact
per-step lane values (lane edges, route, heading, speed limit, red light); the collision and TTC labels come from
constant-velocity rollouts in which lane layout plays no part; and DP's encoder already mixes lane context into the
agent tokens by self-attention.

**Diagnostic (2026-11-30, `ps_safety` seed 0, 5,970 validation samples).** Share of attention:

| | Agents | Static | Lanes | Route + ego |
| --- | --- | --- | --- | --- |
| Even spread over the valid keys | 26.5% | 4.3% | 67.2% | 2.0% |
| Layer 0 | 31.3% | 2.6% | 63.1% | 3.1% |
| Layer 1 | 13.8% | 1.2% | 84.1% | 1.0% |

Attention is focused (each head effectively uses 5–45 of about 98 valid keys), and layer 1 picks lane tokens on
purpose. Hiding key groups at inference, without retraining:

| Keys hidden | Regret | Collision pair acc | TTC pair acc | Step collision AUROC | Step drivable AUROC |
| --- | --- | --- | --- | --- | --- |
| none | 0.0192 | 0.804 | 0.792 | 0.957 | 0.884 |
| lanes | 0.0295 | 0.745 | 0.789 | 0.834 | 0.747 |
| agents | 0.0254 | 0.688 | 0.689 | 0.861 | 0.847 |
| all but ego | 0.0324 | 0.436 | 0.576 | 0.691 | 0.892 |

The trained model uses lane tokens, collision prediction included: after DP's encoder they also carry agent context.
But masking a model that never trained without them overstates the need: hiding everything but ego leaves drivable
AUROC intact (0.892) while hiding only lanes drops it (0.747), so part of the damage is attention redistributed onto
unfamiliar keys. Results on aegis in `~/IDL_project/dps-per-step/runs/attn_diag_ps_safety_seed0.json`.

**Ablation.** A flag `--scene-keys all | no_lanes` that masks the 70 lane positions in the cross-attention key
padding mask, everything else as `ps_safety`. Train seed 0 (about 2.2 h), compare offline, then closed loop on
Test14-hard-100; 3 seeds if within 1 CLS. A tie means the lane tokens can go (109 → 39 keys); a collision gain means
they were competing with agents for attention.

## 4. Stretch: per-step agent scalars

Step tokens carry exact lane geometry per step but nothing exact about agents: a conflict is judged only through
cross-attention to DP's agent tokens. In `e94b99e48b355de6` the pedestrian is in the input and the conflict is within
4 s on 50 of 59 steps, yet S1 rated the colliding plan as safe as the others. The fix is the agent version of the lane
values: exact per-step geometry, computed without gradient and added to each step token.

**Geometry.** At each of the 41 steps: ego's box from the plan's pose and the real footprint (`analytic_metrics.py`);
each agent's box from the latest frame of `neighbor_agents_past`, moved forward at constant velocity (the forecast PDM
uses for the labels); static objects in place; everything in ego's frame at that step.

**Values (about 15 per step).**

| Feature | Why |
| --- | --- |
| Signed box-to-box gap to the nearest vehicle, nearest pedestrian or cyclist, and nearest static object (negative = overlap) | PDM's per-step collision test, split by class |
| Overlap flag per class | the per-step collision label under constant velocity |
| TTC probe: gap from ego's box pushed 0.3, 0.6 and 0.9 s ahead along its heading at the step's speed | PDM's TTC rule |
| Closing speed to the nearest agent (> 0 approaching) | separates converging from moving apart |
| Nearest agent's bearing and relative heading (cos, sin) | PDM's at-fault rules depend on them |
| Nearest agent stopped | hitting a stopped track is always at fault |
| Pedestrian time gap: when ego reaches the pedestrian's crossing point minus when the pedestrian does | flags a conflict even when constant-velocity boxes just miss |

Gaps clipped to about [−2, 20] m; a class with no agent gets a sentinel plus a mask bit. Implementation:
`step_agent_features()` beside `step_lane_features()`, a flag `--step-agents scalars`, values concatenated before
`step_proj`.

**Before training.**

1. Agreement check (CPU): run the overlap and TTC probes as an analytic selector on the existing labels and measure
   agreement with the collision and TTC labels per candidate and per step.
2. Agent pool: DP's input keeps 32 agents with pedestrians and cyclists capped at the nearest 10. The colliding agent
   is missing from it for 0.4% of vehicle collisions, 15% of pedestrian ones and 35% of generic objects. A first
   version on DP's 32 agents tests the idea; a larger pool needs a label regeneration.
3. Cost: batch the computation from the start and time it with `scripts/bench_selectors.py`, since it adds to the
   per-step cost that direction 1 is cutting.

**Gates.** Seed-0 offline screen against `ps_safety` on collision and TTC pair accuracy (0.804 / 0.792), then closed
loop seed 0, then 3 seeds. Also rerun `scripts/diag/probe_selector.py` on the two pedestrian scenes.
