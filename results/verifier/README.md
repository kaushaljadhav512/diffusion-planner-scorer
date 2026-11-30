# Verifier checkpoints and training results

Two runs are kept here: `ps_safety`, the final learned selector, and `w3_oracle`, the first full-data run, kept only
because it is still the default `VERIFIER_CKPT` in `scripts/run_sim.sh` and a few other scripts (to be replaced by
`ps_safety` once branch `per-step-labels` is on `main`). Earlier runs (the week-3 overfit checks and learning-rate sweep,
`w3_ego`, `w4_cv_paired`) were removed on 2026-11-30 and remain in git history; the model lineage and its numbers are
in `docs/verifier_architecture.md`.

Each run has `log.jsonl` (metrics per epoch), `best_metrics.json`, `train.log` and the best-epoch checkpoint `best.pt`.

## `w3_oracle` (superseded, week 3)

Task 3.1: full data, oracle labels, constant ego state; best regret 0.0362 at epoch 10. `diagnostic/`:
`scripts/diagnose_verifier.py`. Load with `Verifier.load(ckpt, "checkpoints/args.json")` on `main`.

## `ps_safety` (final learned selector, 2026-11-29)

`ps_safety/best.pt` is the seed-0 checkpoint of `ps_safety`: S1-EP plus per-step collision and TTC labels
(`docs/verifier_architecture.md`). Best epoch 20 of 30, validation regret 0.0192, mixed pair accuracy
collision 0.804 / TTC 0.792. Also `best_metrics.json`, `log.jsonl` (per epoch) and `train.log`.
SHA-256 `c21f4003ea0ebbe1ed3a57bf9c0f910fb79fa84bbbe2b2484f321ab5beb4eb18`.

**Load it from the `per-step-labels` branch.** Its hparams (`agg_tau`, `speed_skip_current`, `step_heads`) are not
in main's `Verifier` yet, so `Verifier.load(ckpt, "checkpoints/args.json")` fails on main.

Training (branch `per-step-labels`, `~/nuplan/labels/` on aegis):

```
python -m diffusion_planner.scorer.train --data train-labels-2k --labels cv --split-seed 0 --arch timestep \
  --epochs 30 --step-lane scalars --progress-mode ep_cv --progress-weight 0 \
  --sidecar train-labels-2k-epcv train-labels-2k-step --agg-tau 0.2 --speed-skip-current \
  --step-pos-weight 9.8 5.3 10.8 6.2 --step-weight 1 --step-metrics collision ttc --seed 0
```

Closed loop (`SELECTOR=verifier_ep_cv VERIFIER_RAW=computed`, K = 16, noise 1.5), this checkpoint at sampling seed 0:

| Split | NR | R |
| --- | --- | --- |
| Full Test14-hard (272) | 76.87 | 69.55 |
| Test14-hard-100 | 79.64 | 67.89 |

Seed 0 is the best of the three seeds non-reactive; seed 2 is stronger reactive (full Test14-hard R 70.84,
hard-100 R 71.06). 3-seed means are in `docs/run_status.md`. Seeds 1 and 2 stay on aegis in
`~/IDL_project/dps-per-step/runs/ps_safety/seed{1,2}/`.
