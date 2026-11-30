# Verifier training results (week 3)

Per-run `log.jsonl` (metrics per epoch), `best_metrics.json` and `train.log`. Only the `w3_oracle` and `w3_ego` best-epoch checkpoints (`best.pt`) are committed; these early oracle-label runs are superseded (see `docs/verifier_architecture.md`). Load with `Verifier.load(ckpt, "checkpoints/args.json")`.

- `overfit`, `overfit_long`: task 2.12 with the old defaults (batch 64, lr 3e-4; 50 and 600 epochs).
- `sweep/`: 100-sample overfit sweep, 50 epochs; name = `lr<lr>_bs<batch>_rw<rank weight>[_t<rank temperature>]`.
  Best: `lr1e-3_bs16_rw3_t0.02` (regret 0.0004, top-1 0.80).
- `w3_oracle`: task 3.1, full data, oracle labels, constant ego state (best regret 0.0362 at epoch 10).
- `w3_ego`: same with the true ego state (`scripts/patch_ego_state.py`; best regret 0.0333 at epoch 19).
- `scripts/ego_speed_probe.py`: how well the candidates imply the true ego speed (R^2 0.84, n=600).

Reference on val: PDM regret 0.0114 / top-1 0.931, First 0.0564 / 0.271, Random 0.0566.
- `w4_cv_paired`: full data, constant-velocity labels (`--labels cv`, the PDM+SL target), constant ego state
  (`train-labels-2k`), 30 epochs; best regret 0.0379 / top-1 0.837 against CV labels at epoch 11 (PDM+SL: 0 / 1.0).
  Other training arguments were not recorded. `diagnostic_cv/`: `diagnose_verifier.py --labels cv`. Drivable area
  (45%) and collision (32%) cause most of the regret, with within-scene pair accuracy 0.57 and 0.53 (near chance).
  Checkpoint not committed (`runs/w4_cv_paired/best.pt` on the GPU machine).

## `ps_safety` (final learned selector, 2026-11-29)

`ps_safety/best.pt` is the seed-0 checkpoint of `ps_safety`: S1-EP plus per-step collision and TTC labels
(`docs/future_directions.md`, direction 1). Best epoch 20 of 30, validation regret 0.0192, mixed pair accuracy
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
