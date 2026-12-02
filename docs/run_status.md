# Learned verifier: status of runs

Updated 2026-12-01. **Start here.** The project concluded on 2026-12-01; this page is its final state and points to
everything else. Conclusions and future work are near the end.

Goal: a learned verifier that picks among Diffusion Planner's (DP's) K = 16 sampled candidates as well as rule-based
PDM+SL selection, at a lower cost per step. Closed-loop score (CLS) in nuPlan simulation decides; offline regret has
misranked closed loop three times (see "What we learned").

**Final learned selector: `ps_safety`** (S1-EP plus per-step collision and TTC labels; checkpoints of all three
seeds in `results/verifier/ps_safety/`). Final numbers are on the full Test14-hard (272 scenarios, K = 16, 3 seeds):

| Selector | Non-reactive | Reactive | Select ms / step (K = 16) |
| --- | --- | --- | --- |
| vanilla DP | 75.16 ± 0.26 | 68.73 ± 0.11 | 0.02 |
| `pdm_sl` | 75.90 ± 0.20 | **71.95 ± 0.53** | 30.6 |
| **`ps_safety`** | **76.26 ± 0.53** | 69.82 ± 0.91 | 4.3 |

`ps_safety` beats vanilla DP by 1.1 in both modes, ties `pdm_sl` non-reactive (+0.36, inside seed noise) at a seventh
of its selection time, and trails it by 2.1 reactive. Test14-hard-100 is the screening split; details below.

Selection time is with fast inference (encoding reuse, lane pruning and CUDA graph replay), the default since
2026-12-01. It changes no pick, so the scores above, measured before it, still hold: see "Speed: `ps_safety` with fast
inference".

## Documents

The docs in this folder are the source of truth. Results tables live only on this page.

| Document | What it covers |
| --- | --- |
| [future_directions.md](future_directions.md) | the final plan (speed optimization and K ablation, both done) and future work |
| [speed_experiments.md](speed_experiments.md) | speed experiments 1–4: method, correctness checks, commands and result files (results are on this page) |
| [verifier_architecture.md](verifier_architecture.md) | the model (w5 → w6 → S1 → S1-EP → `ps_safety`), how PDM computes each label, training, inference |
| [s1_ep_architecture.md](s1_ep_architecture.md) | S1-EP's target, results and how to reproduce them |
| [s1_closed_loop_diagnosis.md](s1_closed_loop_diagnosis.md) | why S1 hits pedestrians |
| [headroom_report.md](headroom_report.md) | weeks 1–2: best-of-K headroom, noise, `pdm_sl`, runtime |
| [label_report.md](label_report.md) | the training labels, their statistics, how to regenerate them and the sidecars |
| [getting_started.md](getting_started.md) | setting up a new GPU machine |

Also: `results/expert_progress_oracle.md` (`oracle_ep`), `scripts/diag/README.md` (diagnostic scripts).

## Results: Test14-hard-100 (100 scenarios), K = 16, 3 seeds

Non-reactive CLS unless noted; open-loop score (OLS) where run. Noise 1.5 unless noted. Tables:
`results/selectors_test14-hard_seeds.csv` (per config, with per-metric means), `results/selectors_test14-hard_runs.csv`
(per run), `results/open_loop_test14-hard-100.csv` (OLS per metric). Differences under about 1.5 CLS between 3-seed
means are within seed noise. Select ms / step: median time to pick among the 16 candidates per planning step, measured
without contention (see "Speed" below); — = not timed cleanly.

| Selector | What it is | CLS (mean ± sd) | OLS | Select ms / step | Deployable |
| --- | --- | --- | --- | --- | --- |
| `oracle_ep` | PDM with logged agent futures, progress vs the human's logged progress | 80.14 ± 0.35 |  | — | no |
| `pdm_sl_ep` | PDM+SL, progress vs the human's logged progress (true-E ceiling) | 79.83 ± 0.45 |  | — | no |
| `pdm_sl_ep_cv` | PDM+SL, progress vs ego speed × 4 s | **79.17 ± 0.58** |  | — | yes, best deployable |
| `oracle_sl` | PDM+SL with logged agent futures | 78.76 ± 0.57 |  | — | no |
| `pdm_sl_ep_median` | PDM+SL, progress vs median of the candidates' progress | 78.73 ± 0.62 |  | — | yes |
| `pdm_sl` | PDM-Closed scoring + speed-limit metric, CLS weights (the verifier's teacher) | 78.52 ± 0.51 | 67.99 ± 0.60 | 30.6 | yes |
| `pdm_sl_ep_ca` | PDM+SL, progress vs constant-acceleration estimate | 78.16 ± 0.66 |  | — | yes |
| `pdm_sl_ep_first` | PDM+SL, progress vs candidate 0 (noise 0.5 / 1.5) | 77.83 ± 0.37 |  | — | yes |
| **`ps_safety`** | S1-EP + per-step collision and TTC labels (`--step-weight 1 --step-metrics collision ttc --agg-tau 0.2`) | **77.45 ± 1.96** |  | 7.7 (same network as S1-EP) | yes, **final learned selector** |
| vanilla DP | candidate 0 at noise 0.5 | 77.43 ± 0.43 |  | 0.02 | yes |
| S1-EP | S1 retrained, `--progress-mode ep_cv` | 76.84 ± 1.75 |  | 7.7 | yes |
| S1 | per-step verifier + 14 lane values per step | 75.60 ± 1.43 | 64.17 ± 0.88 | 6.9 | yes |
| S1 + E at inference | S1 checkpoints, `verifier_ep_cv`, no retraining | 75.53 ± 0.79 |  | — | yes |
| w6 | per-step verifier | 75.52 ± 2.25 | 64.36 ± 1.70 | 4.2 | yes |
| `first` | candidate 0 at noise 1.5 | 75.13 ± 0.68 | 67.58 ± 1.56 | 0.02 | yes |

- Reactive CLS: `pdm_sl` 74.18 ± 0.26, `first` 73.00 ± 0.52, vanilla DP 70.66 ± 0.50, `ps_safety` 69.84 ± 1.71.
- Full Test14-hard (272 scenarios): see "Scale-out" below.
- Minimum E (2026-11-30): `pdm_sl_ep_cv` with a floor on E scored 78.93 ± 0.53 (E ≥ median progress, `cv_med`) and
  78.94 ± 0.53 (E ≥ min(median, speed limit × 4 s), `cv_floor`), against 79.17 ± 0.58 without one. No gain; closed.
- Per-metric (NR, 3-seed means): `ps_safety` collision-free 88.5%, TTC 79.7%, route progress 90.5%, comfort 93.7%;
  S1-EP 87.8 / 77.3 / 89.6 / 94.7; S1 87.0 / 77.7 / 93.1 / 87.7; `pdm_sl` 89.5 / 78.7 / 93.3 / 93.3.
- Offline validation regret (cv labels, split seed 0, 5,970 samples; lower is better, random 0.0625): w5 0.0370, w6
  0.0352, w7 classifier 0.0364, S1 0.0324 ± 0.0010, S2 0.0327. S1-EP 0.0196 ± 0.0009 and `ps_safety` 0.0192 (seed 0)
  against their own (different) target, so not comparable with the rest.

## Scale-out: `ps_safety` on the full split and reactive (2026-11-30)

K = 16; `ps_safety` and `pdm_sl` at noise 1.5, vanilla DP = `first` at noise 0.5; 3 seeds (verifier seed = sampling
seed). NR = non-reactive agents, R = reactive. Batch `scripts/batches/run_scaleout.sh`; summaries on
aegis in `~/IDL_project/dps-per-step/runs/scaleout_{100,full}_summary.txt`.

| Split | Vanilla DP | `pdm_sl` | `ps_safety` |
| --- | --- | --- | --- |
| Full Test14-hard, NR | 75.16 ± 0.26 | 75.90 ± 0.20 | **76.26 ± 0.53** |
| Full Test14-hard, R | 68.73 ± 0.11 | **71.95 ± 0.53** | 69.82 ± 0.91 |
| Test14-hard-100, NR | 77.43 ± 0.43 | **78.52 ± 0.51** | 77.45 ± 1.96 |
| Test14-hard-100, R | 70.66 ± 0.50 | **74.18 ± 0.26** | 69.84 ± 1.71 |

Per-metric 3-seed means (%):

| Split | Selector | Collision-free | TTC | Making progress | Route progress | Comfort |
| --- | --- | --- | --- | --- | --- | --- |
| Full, NR | vanilla DP | 87.2 | 77.5 | 98.5 | 89.7 | 91.4 |
| Full, NR | `pdm_sl` | 87.0 | 77.9 | 97.9 | **91.3** | 93.5 |
| Full, NR | `ps_safety` | **88.2** | **78.7** | 98.2 | 88.4 | **93.6** |
| Full, R | vanilla DP | 86.7 | 79.8 | 92.5 | 76.7 | 85.8 |
| Full, R | `pdm_sl` | 87.0 | 80.4 | **94.9** | **80.5** | 85.8 |
| Full, R | `ps_safety` | **87.2** | **80.4** | 92.4 | 76.3 | **87.5** |
| 100, R | vanilla DP | **85.8** | 78.7 | 94.0 | 79.6 | 83.7 |
| 100, R | `pdm_sl` | **85.8** | **81.3** | **96.0** | **84.2** | 84.3 |
| 100, R | `ps_safety` | 84.7 | 77.3 | 94.0 | 80.0 | **86.0** |

- Non-reactive, full split: `ps_safety` is the best of the three, +0.36 over `pdm_sl` (inside seed noise) and +1.10 over
  vanilla, with the best collision-free and TTC rates. So the hard-100 result (level with vanilla) does not carry over:
  on 272 scenarios the learned selector beats vanilla and ties `pdm_sl`.
- Reactive: `pdm_sl` leads by 2.1 (full) and 4.3 (hard-100). On the full split `ps_safety` keeps its safety edge but
  loses on making progress and route progress (92.4 / 76.3 vs 94.9 / 80.5), where it is no better than vanilla. On
  hard-100 it also loses collision-free and TTC. Likely cause: distribution shift. The verifier's labels use the same
  constant-velocity agent forecasts `pdm_sl` uses at test time, but come only from states reached in non-reactive
  rollouts; with reactive agents the ego reaches states the verifier never saw, while `pdm_sl` scores any state
  exactly. Not planned to fix.
- Timing in these batch runs is not clean (`pdm_sl` shows 43 ms per selection against 30.6 ms clean; `ps_safety` shows
  36 ms in reactive hard-100 against 7.7 ms clean). Use the "Speed" section for runtime, and re-time before quoting.

## Per-step labels: E3–E5 (2026-11-29)

The E-series plan was in `docs/future_directions.md` before 2026-11-30 (see git history). All runs on S1-EP's settings plus
`--agg-tau 0.2 --speed-skip-current --step-pos-weight 9.8 5.3 10.8 6.2`; runs and logs on aegis in
`~/IDL_project/dps-per-step/runs/`.

**E4, closed loop, seed 0** (Test14-hard-100, non-reactive, K = 16, noise 1.5; checkpoint = lowest-regret epoch):

| Selector | CLS | Collision-free | TTC | Drivable | Route progress | Comfort |
| --- | --- | --- | --- | --- | --- | --- |
| **`ps_safety`** (step loss on collision and TTC only) | **79.64** | **90.0** | **81.0** | 96.0 | 90.7 | 95.0 |
| `pdm_sl` | 78.96 | 89.0 | 79.0 | 95.0 | 93.9 | 93.0 |
| S1-EP | 78.11 | 88.5 | 78.0 | 96.0 | 89.0 | 94.0 |
| `ps_main` (step loss on all five metrics) | 75.61 | 86.5 | 77.0 | 95.0 | 89.1 | 95.0 |
| `ps_w03` (all five, weight 0.3) | 75.47 | 87.0 | 78.0 | 95.0 | 89.1 | 94.0 |

`ps_w03` had the best regret and the second-best collision pair accuracy offline and lost 2.6 CLS to S1-EP: the
third time offline numbers misranked closed loop.

**E5, `ps_safety` on 3 seeds** (verifier seed = sampling seed):

| Selector | Seed 0 | Seed 1 | Seed 2 | CLS (mean ± sd) | Collision-free | TTC | Route progress | Comfort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pdm_sl` | 78.96 | 77.96 | 78.64 | **78.52 ± 0.51** | **89.5** | 78.7 | **93.3** | 93.3 |
| `ps_safety` | 79.64 | 76.85 | 75.85 | 77.45 ± 1.96 | 88.5 | **79.7** | 90.5 | 93.7 |
| S1-EP | 78.11 | 77.56 | 74.85 | 76.84 ± 1.75 | 87.8 | 77.3 | 89.6 | **94.7** |

`ps_safety` fails the E5 gate: +0.61 over S1-EP (paired by seed +1.53, −0.71, +1.00), inside seed noise, and 1.07
below `pdm_sl`. The gain is in the targeted metrics: collision-free +0.7, TTC +2.4 (above `pdm_sl`'s), so it is the
best TTC so far; route progress stays 2.8 below `pdm_sl`. Seed 0's 79.64 was its best draw.

**τ ablation, seed 0:** `ps_safety_tau1` (`ps_safety` with `--agg-tau 1`) scored **75.91** in closed loop (collision-free
87.0, TTC 78.0, route progress 90.9), 3.73 below `ps_safety` seed 0. Offline it was worse on every measure too (regret
0.0200, collision 0.764, TTC 0.785, drivable 0.563, best epoch 11). The per-step loss needs τ = 0.2.

**E3, offline screen, seed 0** (5,970 validation samples; pair accuracy on 240 mixed collision and 417 mixed TTC
samples; lowest-regret epoch):

| Run | `--step-weight` / metrics | Best epoch | Regret | Collision pair acc | TTC pair acc | Drivable pair acc |
| --- | --- | --- | --- | --- | --- | --- |
| S1-EP seed 0 (reference) | — | | 0.0197 | 0.752 | 0.794 | 0.683 |
| `ps_safety` | 1 / collision, TTC | 20 | 0.0192 | **0.804** | 0.792 | 0.630 |
| `ps_w03` | 0.3 / all five | 15 | **0.0182** | 0.767 | 0.767 | 0.679 |
| `ps_main_tau1` | 1 / all five, τ = 1 | 17 | 0.0192 | 0.724 | 0.722 | 0.693 |
| `ps_main` | 1 / all five | 23 | 0.0183 | 0.706 | 0.774 | 0.711 |
| `ps_w3` | 3 / all five | 15 | 0.0200 | 0.688 | 0.756 | **0.721** |
| `ps_tau` | 0 (aggregation change only) | 24 | 0.0206 | 0.690 | 0.777 | 0.684 |

A per-step loss on all five metrics helps drivable ranking and hurts collision ranking; on collision and TTC alone it
does the reverse.

## K ablation, step 2: `first` and `pdm_sl` (2026-11-30)

Plan: [future_directions.md](future_directions.md), direction 4. Test14-hard-100, non-reactive, noise 1.5, seeds 0–2,
run on the lab PC (3 workers sharing one RTX 4080). K = 16 rows are the existing runs. Per-run and per-config rows are
in `results/selectors_test14-hard_runs.csv` and `results/selectors_test14-hard_seeds.csv`.

| K | `first` CLS | `pdm_sl` CLS | `pdm_sl` − `first` | `pdm_sl` collision-free | `pdm_sl` TTC | `pdm_sl` route progress |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 74.95 ± 1.09 | 77.09 ± 0.30 | +2.14 | 88.0 | 76.3 | 93.8 |
| 8 | 75.18 ± 0.81 | 77.60 ± 0.76 | +2.41 | 89.2 | 77.3 | 93.2 |
| 16 | 75.13 ± 0.68 | 78.52 ± 0.51 | +3.39 | 89.5 | 78.7 | 93.3 |
| 32 | 74.89 ± 0.91 | 79.14 ± 0.67 | +4.26 | 90.5 | 79.7 | 93.2 |
| 64 | 75.32 ± 1.67 | **79.35 ± 0.09** | +4.02 | 90.5 | 81.0 | 93.1 |

- `pdm_sl` gains with K up to about 32 and then flattens (32 → 64 is inside seed noise). The gain is collisions and TTC;
  route progress does not change. `first` is flat, as expected.
- `pdm_sl` at K = 64 (79.35) is above `pdm_sl_ep_cv` at K = 16 (79.17), the best deployable selector in the table above.
- Equal selection time, from the clean timings below: `pdm_sl` at K = 4 (16.8 ms) scores 77.09, already above S1-EP at
  K = 16 (76.84, 7.7 ms). S1-EP needs more than 77.09 at K = 64 (16.8 ms) to win at equal time. S1-EP at K = 4 / 8 / 32
  / 64 is next and needs its checkpoints.
- The `select_ms` in these rows comes from 3 workers on one GPU, so use the clean timings below for speed.

## K ablation, step 3: S1-EP and `ps_safety` (2026-11-30)

Same setup as step 2 (Test14-hard-100, non-reactive, noise 1.5, seeds 0–2, lab PC; verifier seed = sampling seed,
checkpoints `results/verifier/s1_ep_cv_seed<n>/` and `results/verifier/ps_safety/[seed<n>/]`). K = 16 rows are the
existing E5 runs. Rows are in the same two CSVs (`dp_k<K>_verifier_ep_cv_s1ep_noise1.5*`,
`dp_k<K>_verifier_ep_cv_ps_safety_noise1.5*`).

| K | `first` | `pdm_sl` | S1-EP | `ps_safety` | `ps_safety` collision-free | `ps_safety` TTC | `ps_safety` route progress |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 74.95 ± 1.09 | 77.09 ± 0.30 | 75.87 ± 0.51 | **77.90 ± 1.08** | 88.8 | 78.3 | 91.6 |
| 8 | 75.18 ± 0.81 | 77.60 ± 0.76 | 76.44 ± 1.85 | 77.17 ± 0.25 | 87.8 | 79.0 | 90.9 |
| 16 | 75.13 ± 0.68 | 78.52 ± 0.51 | 76.84 ± 1.75 | 77.45 ± 1.96 | 88.5 | 79.7 | 90.5 |
| 32 | 74.89 ± 0.91 | 79.14 ± 0.67 | 76.61 ± 1.20 | 76.61 ± 2.29 | 86.8 | 78.7 | 90.0 |
| 64 | 75.32 ± 1.67 | **79.35 ± 0.09** | 75.27 ± 0.89 | 76.97 ± 1.03 | 88.0 | 78.7 | 89.6 |

Per seed, `ps_safety` (seeds 0 / 1 / 2): K = 4 76.90 / 77.77 / 79.04, K = 8 77.39 / 76.91 / 77.20, K = 32 78.67 /
74.14 / 77.01, K = 64 78.16 / 76.37 / 76.39.

- The learned selectors do not gain from K. S1-EP rises slightly to K = 16 and falls at K = 64 (75.27, level with
  `first`), the winner's-curse pattern: more candidates give its scoring errors more chances to pick a bad one.
  `ps_safety` is flat at about 77 from K = 4 to 64; it avoids S1-EP's drop at K = 64 (+1.70) but every K-to-K
  difference is inside seed noise.
- Only `pdm_sl` turns more candidates into score: from K = 16 up it leads `ps_safety` by 1.1 to 2.5.
- Route progress falls with K for both learned selectors (`ps_safety` 91.6 → 89.6, S1-EP 91.0 → 88.4) while `pdm_sl`'s
  stays at 93; their collision and TTC rates do not improve with K.
- Equal selection time (clean timings below; `ps_safety` has S1-EP's network): at 16.8 ms, `ps_safety` K = 64 (76.97)
  ties `pdm_sl` K = 4 (77.09), where S1-EP K = 64 lost by 1.8. The best score at the lowest time is `ps_safety` at
  K = 4 (77.90, 6.6 ms), 0.81 above `pdm_sl` at K = 4 (16.8 ms) but inside seed noise.

## Speed experiments 1–4: `ps_safety` (2026-11-30, cached scenes)

Direction 1 of [future_directions.md](future_directions.md). **Retained: 1 + 2(a) + 4, with CPU route progress.**
None of them changes a pick, so there are no new closed-loop runs. Method, correctness checks and commands are in
[speed_experiments.md](speed_experiments.md).

Setup: RTX 4090, PyTorch 2.0.0, batch 1, sampling seed 0, 50 cached scenes and 10 warmups per group, the three
`ps_safety` checkpoints (training seeds 0–2). Each value is the mean over checkpoints of each checkpoint's median
selection time. Every experiment is one session against its own baseline, so the savings must not be added across
rows. These are selection times on cached scenes, not whole-planner or closed-loop timings; a clean closed-loop
re-timing of the retained configuration is still to do.

| Experiment | Baseline in the session | K | Baseline ms | With it ms | Saving | Checks | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Reuse the sampler's encoding | own encoder | 16 | 6.26 | 4.25 | 32.1% | 150/150 picks, logits identical | keep |
| 2(a). Prune lanes near the plans | 1 | 16 | 4.31 | 4.19 | 2.7% | 300/300 features, logits, picks identical | keep |
| | | 64 | 12.07 | 4.75 | 60.6% | | |
| 2(b). `torch.compile` the lane geometry | 1 + 2(a) | 16 | — | — | — | failed: 1 of 112 logits outside 1e-5 | removed |
| 3. Route progress on the GPU | 1 + 2(a) | 16 | 4.70 | 4.81 | −2.3% | 300/300 within 1e-5, picks identical | removed; CPU kept |
| | | 64 | 4.83 | 4.72 | 2.4% | | |
| 4. CUDA graph replay of the network | 1 + 2(a) | 16 | 4.18 | **3.59** | 14.1% | 300/300 logits bitwise identical | keep (opt-in) |
| | | 64 | 4.69 | **4.53** | 3.3% | | |

Isolated components (same sessions, mean of checkpoint medians):

| Component | K | Before ms | After ms |
| --- | --- | --- | --- |
| Lane features, 2(a) | 16 | 2.36 | 1.82 |
| | 64 | 9.50 | 2.16 |
| Route progress, 3 (CPU → GPU) | 16 | 0.78 | 0.98 |
| | 64 | 0.89 | 0.90 |
| Verifier network, 4 | 16 | 1.00 | 0.44 |
| | 64 | 1.01 | 0.82 |

- With all retained, `ps_safety` selects in **3.59 ms at K = 16 and 4.53 ms at K = 64**, against 7.7 and 16.8 ms in
  the closed-loop timing below (a different GPU, RTX 5080, and whole-planner conditions, so not a like-for-like
  ratio).
- Graph replay needs one preparation per checkpoint and K: 43.7–63.0 ms and about 9 MiB, repaid after roughly 80
  selections at K = 16 and 320–430 at K = 64. It requires batch 1 and a fixed input signature.
- The p90 improves in every group for 1, 2(a) and 4. 2(a) wins 140/150 pairs at K = 16 and 150/150 at K = 64; graph
  replay wins all 300 pairs.
- In simulation, encoding reuse is on by default; pruning needs `prune_lanes=True` on the selector, and graph
  replay is not wired into the planner yet.
- 2(b) stopped in the first warmup: features agreed to 8e-7, but one progress logit differed by 7.4e-5. The
  selector replaces that logit with CPU progress and the pick matched, but the acceptance check was not relaxed.

Files: `results/runtime_encoding_reuse_ps_safety_k16_repeat1.csv`, `results/runtime_lane_pruning{,_scenes}.csv`,
`results/runtime_lane_compile_probe*`, `results/runtime_route_progress{,_scenes}.csv`,
`results/runtime_cuda_graph{,_scenes,_preparation}.csv`, each with its log. An earlier S1-EP round of the same
experiments is superseded by these runs.

## Speed: `ps_safety` with fast inference (2026-12-01, clean)

Speed experiments 1 + 2a + 4 in closed loop (`VERIFIER_FAST=1`, the default in `scripts/run_sim.sh`; `VERIFIER_FAST=0`
runs the plain path). Same setup as "Speed" below: aegis (RTX 5080), single worker, idle GPU, the same 10 scenarios,
NR, noise 1.5, seed 0, medians over scenarios of each scenario's median (`results/runtime_ps_safety_fast.csv`). The
CUDA graph is captured once per scenario (about 50 ms) before the first timed step. "Encoding reuse only" is the
plain path since PR #2 merged; "before" is the 2026-11-28 timing below.

| `ps_safety`, ms per step | Select, K = 4 | Select, K = 16 | Select, K = 64 | Whole step, K = 16 | Whole step, K = 64 |
| --- | --- | --- | --- | --- | --- |
| Before (no speed-ups) | 6.6 | 7.7 | 16.8 | 73.4 | |
| Encoding reuse only | 4.28 | 5.27 | 14.32 | 71.3 | 84.7 |
| **Fast inference** | **4.07** | **4.27** | **5.24** | **70.2** | **75.8** |
| `pdm_sl` | 16.8 | 30.6 | 88.3 | 98.8 | |
| Fast speed-up over before | 1.6× | 1.8× | 3.2× | 3.2 ms saved | |
| Fast speed-up over `pdm_sl` | 4.1× | **7.2×** | **16.9×** | 28.6 ms saved | |

- Same picks: in these runs the per-scenario scores of plain and fast are identical at every K. On Test14-hard-100
  (K = 16, seed 0) fast inference reproduces `ps_safety`'s run from 2026-11-29 exactly: 79.64 NR, every scenario's
  score identical, and reactive likewise (67.89 R, every scenario identical; run `dp_k16_verifier_ep_cv_ps_safety_fastcheck_noise1.5`).
- Only selection gets faster. DP sampling (25.8 ms at K = 16, 29.9 at K = 64) and the rest of the planner step are
  unchanged, so the whole step drops by 3.2 ms at K = 16 (against before) and 8.9 ms at K = 64 (against encoding reuse
  only).
- Lane pruning carries the K = 64 gain (14.3 → 5.2 ms); at K = 4 and 16 most of the gain is encoding reuse.

## Speed (2026-11-28, clean)

Single-worker closed-loop simulations on aegis (RTX 5080) with nothing else on the GPU or CPU, the same 10 scenarios
(Test14-hard-100, first 10), non-reactive, noise 1.5, seed 0; the planner's own timer with CUDA sync. Medians over
scenarios of each scenario's median, ms per planning step (`results/runtime_selectors_sim.csv`,
`scripts/batches/run_timing.sh`). DP sampling is 25.5–26.0 ms at K = 16 in every run, the same as in isolation, so the
runs were uncontended.

| Selector | Select, K = 4 | Select, K = 16 | Select, K = 64 | Whole step, K = 16 |
| --- | --- | --- | --- | --- |
| `first` | | 0.02 | | 65.6 |
| w6 | | 4.2 | | 69.5 |
| S1 | | 6.9 | | 72.4 |
| **S1-EP** (= `ps_safety`'s network) | 6.6 | **7.7** | 16.8 | 73.4 |
| `pdm_sl` | 16.8 | 30.6 | 88.3 | 98.8 |
| S1-EP speed-up over `pdm_sl` | 2.5× | **4.0×** | 5.3× | 25 ms saved |

`ps_safety` has the same network and inference path as S1-EP (the per-step labels change training only), so these
timings apply to it; a clean re-timing of `ps_safety` itself is part of [future_directions.md](future_directions.md),
direction 1.

- Means over steps are higher for `pdm_sl` (36.7 ms at K = 16, 118.9 at K = 64) and unchanged for the verifiers, so
  the speed-up on means is 4.7× at K = 16 and 7.1× at K = 64. PDM's cost grows with K; S1-EP's nearly flat until its
  lane features grow at K = 64.
- Breakdown (`results/runtime_selectors_micro.csv`, `scripts/bench_selectors.py`, 50 cached scenes): at K = 16 S1-EP's
  6.5 ms forward pass is 2.9 ms of per-step lane features and 2.2 ms of its own DP encoder pass; route progress adds
  0.7 ms on CPU. At K = 64 the lane features take 11.2 ms of 15.5. Passing the sampler's encoding to the selector
  was estimated to save about 2.2 ms in that earlier breakdown; it measures 2.0 ms (see "Speed experiments 1–4"
  above).
- The older grid timings (`select_ms` in `results/selectors_test14-hard_*.csv`) come from many workers sharing one GPU
  and are not comparable: GPU work (the verifiers) queues behind other workers, PDM's CPU work mostly does not, so
  they showed S1-EP at 42.6 ms against `pdm_sl`'s 43.9.

## Speed experiment 5: `ps_safety` without lane features (2026-11-30, closed)

The `ps_safety` recipe with `--step-lane scalars` removed (no per-step lane features; otherwise identical, seed 0).
Checkpoint, metrics, per-epoch log and training log in `results/verifier/ps_safety_nolane/`. Training took 50 min on
aegis (about 1.7 min per epoch, against about 3.9 for `ps_safety`).

| Seed 0, validation (best epoch) | Best epoch | Regret | Collision / TTC pair acc | Drivable pair acc | Step collision / drivable AUROC |
| --- | --- | --- | --- | --- | --- |
| `ps_safety` | 20 | **0.0192** | **0.804** / 0.792 | **0.630** | **0.957** / 0.884 |
| `ps_safety_nolane` | 16 | 0.0230 | 0.784 / 0.786 | 0.509 | 0.942 / 0.868 |

Without lane features the verifier cannot rank candidates by drivable area (0.51, chance); regret is 0.0038 worse.

Closed loop, Test14-hard-100, NR, K = 16, noise 1.5, seed 0 (`verifier_ep_cv`, `VERIFIER_RAW=computed`), and clean
selection timing (single worker, idle GPU, 10 scenarios, median over scenarios of each scenario's median;
`results/runtime_speed_exp5_2c.csv`):

| Selector | CLS (seed 0) | Collision-free | TTC | Drivable | Select ms, K = 16 | Select ms, K = 64 |
| --- | --- | --- | --- | --- | --- | --- |
| `ps_safety` | **79.64** (3 seeds 77.45 ± 1.96) | 90.0 | 81.0 | 96.0 | 7.76 | 16.82 |
| `ps_safety_nolane` | 75.92 | 86.0 | 77.0 | 95.0 | **5.09** | **5.58** |
| w6 (no lanes, PDM progress; 3 seeds) | 75.52 ± 2.25 | | | | 4.2 | |

Dropping the lane features saves 2.7 ms per step at K = 16 and 11.2 at K = 64, and costs 3.7 CLS against `ps_safety`'s
seed 0 (1.5 against its 3-seed mean). It scores below vanilla DP (77.43) and about where w6 did, so the lane features
are worth their cost; the signed-distance raster (speed experiment 2c, below) keeps the score. Closed on 2026-12-01
without seeds 1 and 2.

## Speed experiment 2c: signed-distance raster lane features (2026-12-01, closed, not merged)

`--step-lane raster`: the corner and route signed distances, on-route flag and lane count among the 14 per-step lane
scalars read from per-scene rasters (0.2 m, over the candidates' bounding box) instead of exact polygon tests; needs
retraining. Code, checkpoints (`results/verifier/ps_safety_raster/`, seeds 0–2), `scripts/bench_raster.py` and
`results/raster_bench.json` stay on branch `raster-lane-features` (Shubham, PR #4). Feature accuracy on 100 validation
scenes: corner error p99 0.06–0.07 m, max 0.11 m; lane count agrees on 96–98% of states.

| Test14-hard-100 NR, 3 seeds | CLS | Collision-free | TTC | Drivable | Select ms, K = 16 | Select ms, K = 64 |
| --- | --- | --- | --- | --- | --- | --- |
| `ps_safety` | 77.45 ± 1.96 | 88.5 | 79.7 | 95.0 | 7.76 | 16.82 |
| `ps_safety_raster` | 78.11 ± 0.13 | 88.7 | 79.3 | 96.0 | 7.35 | 10.15 |

Per seed, raster 78.21 / 78.15 / 77.96 against 79.64 / 76.85 / 75.85. The raster is not worse than `ps_safety` and
is much steadier across seeds, but with 100 scenarios it does not show it is better. Its speed-up is mostly at
K = 64, where lane pruning (experiment 2a) already cuts the lane features from 9.5 to 2.2 ms without retraining, so
it was not merged. Training is slower (about 5.5 against 3.9 min per epoch). Timings are clean single-worker
closed-loop selection on an RTX 5080 (`results/runtime_speed_exp5_2c.csv`).

## Earlier checks: learning curve and reactive agreement (2026-11-11)

Two week-3 checks whose code stays on branches `learning-curve` and `reactive-agreement` (not merged); their results
are in `results/`.

**Learning curve.** The week-3 verifier (before the per-step architecture, oracle labels) trained on 10 / 25 / 50 /
100% of the 1,793 training scenarios, 3 seeds each, with the same number of gradient steps (20 epochs of the full
data), evaluated on the same 5,970 validation samples (`results/verifier/learning_curve.csv`,
`scripts/run_learning_curve.sh`):

| Training scenarios | 179 (10%) | 448 (25%) | 896 (50%) | 1,793 (100%) |
| --- | --- | --- | --- | --- |
| Validation regret (mean ± sd) | 0.0375 ± 0.0006 | 0.0357 ± 0.0021 | 0.0362 ± 0.0008 | 0.0354 ± 0.0001 |
| Top-1 | 0.811 | 0.826 | 0.835 | 0.849 |

PDM+SL's regret on the same samples is 0.0114, random 0.0566. Regret is flat from 25% on, so more labels of the same
kind would not have closed the gap to PDM+SL; the gains since came from the architecture (per-step tokens, lane
values), the progress target and per-step labels instead.

**Reactive agreement.** In reactive simulation, is PDM+SL's pick (constant-velocity forecasts) still the best
candidate when candidates are scored against reactive IDM agents that respond to each plan? 100 training scenarios
(`train-agree-100`), K = 16, noise 1.5, PDM+SL driving, scored every 2 s: 526 steps
(`results/agreement_train-agree-100.md`, `.txt`, `.csv`):

| Pick, scored against reactive agents | Among the best | 95% CI (by scenario) | Regret |
| --- | --- | --- | --- |
| PDM+SL (constant velocity) | 93.7% | 90.9–96.2% | 0.0083 |
| Logged agent futures | 83.8% | 78.4–89.2% | 0.0169 |
| First sample | 21.9% | 17.0–27.2% | 0.0522 |
| Random | 21.2% | | 0.0554 |

- Constant velocity is a good stand-in for reactive agents: PDM+SL's agreement with reactive scoring (93.7%) matches
  its agreement with logged-future scoring (91.3% on the same states). Logged futures are a worse model of reactive
  traffic (twice the regret), which is why the verifier trains on the constant-velocity labels (`metrics_cv`).
- So labels from reactive rollouts would add little, which supports reading `ps_safety`'s reactive gap (see
  "Scale-out") as distribution shift in the states it visits, not a wrong agent model in its labels.
- PDM+SL's misses concentrate in `changing_lane` (regret 0.035), `traversing_pickup_dropoff` (0.033) and
  `near_multiple_vehicles` (0.022). The forked reactive agents reproduced the simulation's next step exactly on all
  526 steps.

## What we learned (2026-11-25 to 12-01)

1. **Offline regret does not predict closed loop.** S1 halves random's regret offline but keeps only about 14% of
   PDM+SL's closed-loop gain; S1 with E at inference cuts regret 29% offline and gains nothing in closed loop.
2. **S1's loss vs PDM+SL is pedestrian collisions** (`docs/s1_closed_loop_diagnosis.md`): 2.45 of 2.92 points; two
   `waiting_for_pedestrian_to_cross` scenarios carry two-thirds. S1's collision head rates colliding and safe
   candidates alike (pair accuracy 0.25 in one scene), so the progress term decides. In one scene the pedestrian was
   outside DP's agent input (the nearest 10 pedestrians only, `max_ped_bike = 10`). The 4 s horizon and the spacing of
   the 41 scored states are not the cause.
3. **The headroom above PDM+SL is in the progress definition, not in agent forecasts.** Progress vs the human's logged
   progress adds +1.31 CLS (ceiling 79.83); logged agent futures add only 0.31. The gain is TTC and comfort; route
   progress is unchanged. Constant-velocity E recovers about half (79.17).
4. **Raw progress can be computed** from the 40th planned pose along chained route lanes (`route_progress.py`): 0.77 m
   mean error vs PDM's LQR-tracked label. Swapping it into S1 without retraining does not help; S1's learned progress is
   not a hidden safety signal.
5. **`train-labels-2k-ego` holds the human's logged speed**, not the PDM-driven ego's. The simulated ego's speed comes
   from the label run's simulation logs (sidecar `~/nuplan/labels/train-labels-2k-epcv`).
6. **A learned E predictor is hard and may not be needed**: the logged human progress is not a function of the ego's
   state once it drifts from the log; E only needs to not be too high.
7. **S1-EP** (retrained on PDM+SL labels with progress vs ego speed × 4 s, progress computed not learned): +1.24 over S1
   and +1.31 over the inference-only change (every seed). The gain is comfort; collisions and TTC are unchanged.
8. **Per-step collision and TTC labels (`ps_safety`)** sharpen collision ranking offline (pair accuracy 0.752 → 0.804)
   and give the best TTC of any selector (79.7%), +0.61 CLS over S1-EP on hard-100. They need a near-hard max over
   steps (τ = 0.2; τ = 1 loses 3.7 CLS) and hurt when applied to all five metrics through one shared output layer.
9. **Hard-100 can mislead.** On hard-100 `ps_safety` looked level with vanilla DP; on the full Test14-hard it beats it
   by 1.1 and ties `pdm_sl`, with seed spread about a quarter as large. Final numbers use the full split.
10. **Constant-velocity forecasts stand in well for reactive agents** (PDM+SL's pick is best under reactive IDM scoring
    on 93.7% of steps, 2026-11-11), and more labels of the same kind stopped helping at 25% of the data.
11. **A floor on E does not help** (`pdm_sl_ep_cv` with E ≥ median progress: 78.93 vs 79.17), so a stopped ego is not
    what holds route progress back.
12. **The verifier relies on lane tokens in cross-attention**: layer 1 puts 84% of its attention on them, and hiding
    them at inference drops collision pair accuracy 0.804 → 0.745 (`scripts/diag/attn_diag.py`,
    `results/diag/attn_diag_ps_safety_seed0.json`). Whether a model trained without them needs them is open.
13. **More candidates do not help a learned selector** (K ablation): `ps_safety` is flat from K = 4 to 64 and S1-EP
    falls at K = 64, while `pdm_sl` gains up to K = 32.
14. **Most of the selection time was around the network, not in it**: reusing the sampler's encoding, pruning lanes
    and replaying the network as a CUDA graph cut selection from 7.7 to 4.3 ms at K = 16 and from 16.8 to 5.2 ms at
    K = 64 with identical picks.

## Conclusions and future work (project concluded 2026-12-01)

**Result.** `ps_safety`, a per-step transformer verifier trained on PDM+SL labels with progress against the ego's
own speed and per-step collision and TTC labels, is the final learned selector. On the full Test14-hard (K = 16,
3 seeds) it beats vanilla DP by 1.1 CLS in both modes (76.26 NR, 69.82 R), ties `pdm_sl` non-reactive (+0.36, inside
seed noise) and trails it by 2.1 reactive. With fast inference it selects in 4.3 ms per step, against `pdm_sl`'s
30.6 ms, using only information available at deployment.

**Main findings.**

1. Closed-loop CLS is the only reliable judge: offline regret and pair accuracy misranked closed loop three times,
   and Test14-hard-100 alone misled once ("What we learned", items 1 and 9).
2. Defining progress against the ego's own speed (S1-EP) and supervising collision and TTC per step (`ps_safety`)
   were the two changes that moved closed loop.
3. The learned selector does not benefit from more candidates (K ablation, steps 2 and 3): `ps_safety` is flat at
   about 77 from K = 4 to 64 on Test14-hard-100, while `pdm_sl` gains up to about K = 32. Its limit is how well it
   ranks collision and TTC risk, not how many candidates it sees.
4. Selection cost is nearly flat in K with fast inference (4.07 / 4.27 / 5.24 ms at K = 4 / 16 / 64, against
   `pdm_sl`'s 16.8 / 30.6 / 88.3), so `ps_safety` at any K is cheaper than `pdm_sl` at K = 4. `ps_safety` at K = 4
   (77.90) is its best mean at the lowest cost, but not significantly above K = 16.
5. The lane features are worth their cost: removing them loses 3.7 CLS (speed experiment 5), and a retrained raster
   version matches but brings no gain once lanes are pruned (2c).

**Future work** (not done; details in [future_directions.md](future_directions.md)):

- Per-step agent scalars, aimed at collision and TTC ranking: the likeliest route to the reactive gap and to gains
  from larger K.
- Lane tokens in cross-attention: retrain without them (the attention diagnostic shows the current model relies on
  them).
- K ablation follow-ups: score against selection time per selector, and the deciding comparisons (for example
  `ps_safety` K = 4 against `pdm_sl` K = 4) on the full Test14-hard and reactive.
- Optional offline check: regret and top-1 of `ps_safety`, PDM+SL and random when subsampling k of the 16 candidates.

## Where things live (aegis)

All remote work runs on aegis (`ssh aegis`, account shared with Shubham). Ask before using its GPU; check
`nvidia-smi` and `ps -u shubham` first. Its git identity is Shubham's: commit with
`git -c user.name="Kaushal Jadhav" -c user.email=...`.

| What | Path on aegis |
| --- | --- |
| `ps_safety` checkpoints | all three seeds committed: `results/verifier/ps_safety/best.pt` (seed 0) and `seed1/`, `seed2/`; originals on aegis in `~/IDL_project/dps-per-step/runs/ps_safety/seed{0,1,2}/` |
| S1-EP checkpoints, logs, closed-loop batch logs | `~/IDL_project/dps-true-e/runs/s1_ep_cv/seed{0,1,2}/` (`best.pt`, `log.jsonl`), `runs/*.log` |
| S1 checkpoints | `~/IDL_project/dps-step-lane-features/runs/s1_step_lane_scalars/seed{0,1,2}/best.pt` |
| w6 checkpoints | `~/IDL_project/dps-timestep-verifier/runs/w6_timestep/seed{0,1,2}/best.pt` |
| Labels | `~/nuplan/labels/train-labels-2k` (59,760 samples), `-ego` (human's speed patched), `-epcv` (S1-EP sidecar), `-step` (per-step labels, `ps_safety`) |
| Simulation outputs | `$NUPLAN_EXP_ROOT/exp/simulation/<challenge>/<run>/test14-hard-100/<timestamp>/` (scores kept for every run) |
| Kept simulation logs | seed 0 of S1, w6, `pdm_sl` (NR, Test14-hard-100); the label run `dp_k16_label_noise1.5/train-labels-2k/2026-11-01-21-02-35` (needed for the sidecar and `check_carpark_drivable.py`) |
| Diagnostic scripts and outputs | `~/IDL_project/dps-closed-loop/runs/diag/` (copied to `scripts/diag/`, `results/diag/`) |
| Cleanup record (2026-11-26, about 140 GB freed) | `~/cleanup_2026-11-26.txt` |

Checkouts on aegis: `diffusion-planner-scorer` is the `main` branch (the conda env's editable install points there, so
`import diffusion_planner` gets `main`'s code; update with `git pull --ff-only`). `dps-true-e` is a detached checkout of
`origin/main` (update with `git fetch origin && git switch --detach origin/main`); its `runs/` holds the S1-EP runs.
`dps-per-step` is branch `per-step-labels` (merged into `main` on 2026-11-30; `ps_safety`'s runs are in its `runs/`); `dps-min-e`
(branch `min-e`) and `dps-e6` (E6 code, never run) are on side branches. Worktrees on older branches, where code
differs from `main` (run them with `PYTHONPATH=$PWD`): `dps-closed-loop`
(`closed-loop`), `dps-step-lane-features`, `dps-timestep-verifier`, `dps-analytic-pretrain`, `dps-drivable-check`,
`dps-no-lanes`, `dps-timestep-classifier`, `dps-verifier-ablations`.

## Code map

| Piece | Where |
| --- | --- |
| Selectors: `first`, `random`, `pdm`, `pdm_sl`, `pdm_sl_ep`, `pdm_sl_ep_<median\|first\|cv\|ca>`, `oracle*`, `verifier`, `verifier_ep_cv` | `diffusion_planner/scorer/selectors.py`, `SELECTOR=` in `scripts/run_sim.sh` |
| Challenges `nr`, `r`, `ol` (open loop); `VERIFIER_TAG`, `VERIFIER_RAW=predicted\|computed` | `scripts/run_sim.sh` |
| Verifier training, `--progress-mode pdm\|ep_cv`, `--sidecar` | `diffusion_planner/scorer/train.py` |
| `ps_safety` training (`--step-weight`, `--step-metrics`, `--agg-tau`, `--speed-skip-current`, `--step-pos-weight`) | `diffusion_planner/scorer/train.py`; command in `results/verifier/README.md` |
| Run a verifier in closed loop | `SELECTOR=verifier\|verifier_ep_cv VERIFIER_CKPT=<best.pt> VERIFIER_TAG=<name> bash scripts/run_sim.sh dp_k test14-hard-100 nr` (the default `VERIFIER_CKPT` is `results/verifier/ps_safety/best.pt`; use `verifier_ep_cv` with `VERIFIER_RAW=computed` for it) |
| Computed route progress, CLS-style progress score | `diffusion_planner/scorer/route_progress.py` |
| Sidecar builders | `scripts/make_epcv_sidecar.py` (S1-EP), `scripts/make_step_sidecar.py` (per-step labels) |
| Batch scripts used for these runs | `scripts/batches/` |
| Diagnostics (with README) | `scripts/diag/`, outputs in `results/diag/` |
