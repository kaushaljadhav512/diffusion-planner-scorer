# Verifier checkpoints and training results

`ps_safety/` holds the final learned selector, all three training seeds: seed 0 at the top level (`best.pt`,
`best_metrics.json`, `log.jsonl` with metrics per epoch, `train.log`), seeds 1 and 2 in `seed1/` and `seed2/` with the
same files. Seed 0 is the default `VERIFIER_CKPT` in `scripts/run_sim.sh` and the default `--ckpt` of the diagnostic
scripts. Earlier runs (week-3 overfit checks and learning-rate sweep, `w3_oracle`, `w3_ego`, `w4_cv_paired`)
were removed on 2026-11-30 and remain in git history; the model lineage and its numbers are in
`docs/verifier_architecture.md`.

## `ps_safety` (final learned selector, 2026-11-29)

`ps_safety` is S1-EP plus per-step collision and TTC labels (`docs/verifier_architecture.md`). The three seeds differ
only in `--seed` (initialization and data order; same split):

| Checkpoint | Best epoch (of 30) | Val regret | Collision / TTC pair acc | SHA-256 |
| --- | --- | --- | --- | --- |
| `ps_safety/best.pt` (seed 0) | 20 | 0.0192 | 0.804 / 0.792 | `c21f4003ea0ebbe1ed3a57bf9c0f910fb79fa84bbbe2b2484f321ab5beb4eb18` |
| `ps_safety/seed1/best.pt` | 15 | 0.0198 | 0.730 / 0.777 | `68350bb5636fbe32d740c2b91b6b892516d25f26f7da88c613882dc514c6a527` |
| `ps_safety/seed2/best.pt` | 12 | 0.0192 | 0.822 / 0.786 | `94163140fd2e7bef402870a606417b20ee957ab7bdff1d7e2b4fa0860466e683` |

Load with `Verifier.load("results/verifier/ps_safety/best.pt", "checkpoints/args.json")` (or `seed1/best.pt`, `seed2/best.pt`).

Training (labels and sidecars in `~/nuplan/labels/` on aegis; see `docs/label_report.md`):

```
python -m diffusion_planner.scorer.train --data train-labels-2k --labels cv --split-seed 0 --arch timestep \
  --epochs 30 --step-lane scalars --progress-mode ep_cv --progress-weight 0 \
  --sidecar train-labels-2k-epcv train-labels-2k-step --agg-tau 0.2 --speed-skip-current \
  --step-pos-weight 9.8 5.3 10.8 6.2 --step-weight 1 --step-metrics collision ttc --seed <0|1|2>
```

Closed loop (`SELECTOR=verifier_ep_cv VERIFIER_RAW=computed`, K = 16, noise 1.5), each checkpoint at the sampling seed
equal to its training seed (CLS):

| Checkpoint | Full Test14-hard NR | Full Test14-hard R | Test14-hard-100 NR | Test14-hard-100 R |
| --- | --- | --- | --- | --- |
| seed 0 | **76.87** | 69.55 | **79.64** | 67.89 |
| seed 1 | 76.01 | 69.08 | 76.85 | 70.58 |
| seed 2 | 75.89 | **70.84** | 75.85 | **71.06** |
| mean ± sd | 76.26 ± 0.53 | 69.82 ± 0.91 | 77.45 ± 1.96 | 69.84 ± 1.71 |

Seed 0 is the best non-reactive, seed 2 the best reactive. Because training seed and sampling seed move together,
these per-seed gaps mix checkpoint quality with sampling luck.

## `ps_safety_raster` (speed experiment 2c, 2026-11-30)

The `ps_safety` command above with `--step-lane raster` instead of `scalars` (lane distances from per-scene
signed-distance rasters), seed 0. Best epoch 20 of 30: validation regret 0.0198, collision / TTC pair acc 0.756 /
0.780, drivable pair acc 0.642. SHA-256 of `best.pt`: `9b29550b5660553890d3e72ad775fe6c5f40cfe5030efa11e5f42db17dd25155`.
`train.log` is the queue log (the feature benchmark ran before it in a first attempt; its output is
`results/raster_bench.json`). Results: `docs/run_status.md`, "Speed experiment 2c".

Seeds 1 and 2 (`seed1/`, `seed2/`, 2026-12-01), same command with `--seed 1` / `--seed 2`:

| Seed | Best epoch | Regret | Collision / TTC pair acc | Drivable pair acc | CLS (Test14-hard-100 NR) | SHA-256 of `best.pt` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 9 | 0.0194 | 0.805 / 0.819 | 0.633 | 78.15 | `b443d77f529d914c81a1e728695ceff1785d46ba15ddddf2db21473a47798722` |
| 2 | 12 | 0.0190 | 0.807 / 0.788 | 0.603 | 77.96 | `2805ceff7de4ea106dec9e34fa4ec698e59691ae1741cd9c5010e5b5f761a380` |

Their `train.log` holds training and closed loop for that seed; the two seeds trained in parallel, so epochs are about
12 min rather than 5.5.
