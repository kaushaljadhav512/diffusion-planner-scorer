#!/usr/bin/env bash
# ps_safety with the smooth-max temperature at 1 (S1-EP's) instead of 0.2: --step-weight 1 --step-metrics collision
# ttc --agg-tau 1, seed 0. Tests whether ps_safety's gain needs tau = 0.2. Waits for the E5 queue (runs/PS_E5_DONE)
# and for the GPU to be free of other python processes (up to 30 min, else stops).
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
       --agg-tau 1 --speed-skip-current --step-pos-weight "${POSW[@]}"
       --step-weight 1 --step-metrics collision ttc --seed 0)
NAME=ps_safety_tau1
step() { echo "=== $1 ($(date "+%F %T"))"; }
gpu_free() { ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python; }

step "waiting for runs/PS_E5_DONE"
while [ ! -f runs/PS_E5_DONE ]; do sleep 60; done
waited=0
until gpu_free; do
  [ $waited -ge 1800 ] && { step "GPU busy for 30 min, stopping"; nvidia-smi; exit 1; }
  sleep 60; waited=$((waited + 60))
done
step "train $NAME seed 0"
python -m diffusion_planner.scorer.train "${TRAIN[@]}" --out runs/$NAME/seed0 > runs/${NAME}_seed0.log 2>&1 \
  || { echo "    training failed"; tail -20 runs/${NAME}_seed0.log; exit 1; }
grep -E "^\[train\] best" runs/${NAME}_seed0.log
step "all done"; touch runs/PS_SAFETY_TAU1_DONE
