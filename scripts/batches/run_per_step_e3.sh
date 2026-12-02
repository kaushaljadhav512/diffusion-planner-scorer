#!/usr/bin/env bash
# Per-step labels, E3: offline screen on seed 0. Smoke run, then five 30-epoch runs (S1-EP's settings plus the
# per-step options), one after another. A failed run is reported and the queue moves on.
set -u
cd ~/IDL_project/dps-per-step
eval "$(~/miniforge3/bin/conda shell.bash hook)"; conda activate diffusion_planner; source setup/config.env
export PYTHONPATH=$PWD
LABELS=~/nuplan/labels/train-labels-2k
EPCV=~/nuplan/labels/train-labels-2k-epcv
STEP=~/nuplan/labels/train-labels-2k-step
POSW=(9.8 5.3 10.8 6.2)   # sqrt(neg / pos) per failure metric, from E2 (runs/e2_step_stats.json)
TRAIN=(--data $LABELS --labels cv --split-seed 0 --arch timestep --epochs 30 --step-lane scalars
       --progress-mode ep_cv --progress-weight 0 --sidecar $EPCV $STEP
       --agg-tau 0.2 --speed-skip-current --step-pos-weight "${POSW[@]}" --seed 0)
step() { echo "=== $1 ($(date "+%F %T"))"; }

step "smoke training (1 epoch, 5% of train scenarios)"
python -m diffusion_planner.scorer.train "${TRAIN[@]}" --step-weight 1 --epochs 1 --train-frac 0.05 \
  --out runs/ps_smoke > runs/ps_smoke.log 2>&1 || { echo "smoke training failed"; tail -20 runs/ps_smoke.log; exit 1; }
grep -E "^\[train\]|^\[epoch" runs/ps_smoke.log | tail -4

declare -A RUNS=(
  [ps_tau]="--step-weight 0"
  [ps_main]="--step-weight 1"
  [ps_main_tau1]="--step-weight 1 --agg-tau 1"   # added after ps_tau lost to S1-EP: the step loss alone, tau as S1-EP
  [ps_w03]="--step-weight 0.3"
  [ps_w3]="--step-weight 3"
  [ps_safety]="--step-weight 1 --step-metrics collision ttc"
)
for name in ps_tau ps_main ps_main_tau1 ps_w03 ps_w3 ps_safety; do
  step "train $name: ${RUNS[$name]}"
  # shellcheck disable=SC2086
  python -m diffusion_planner.scorer.train "${TRAIN[@]}" ${RUNS[$name]} --out runs/$name/seed0 \
    > runs/${name}_seed0.log 2>&1 || { echo "    $name failed"; tail -20 runs/${name}_seed0.log; continue; }
  grep -E "^\[train\] best" runs/${name}_seed0.log
done
step "all done"; touch runs/PS_E3_DONE
