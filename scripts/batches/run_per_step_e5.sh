#!/usr/bin/env bash
# Per-step labels, E5: the E4 winner (ps_safety: --step-weight 1 --step-metrics collision ttc) on seeds 1 and 2,
# then closed loop for both (Test14-hard-100, non-reactive, K = 16, noise 1.5, verifier seed = sampling seed).
# Waits for the E4 queue (runs/PS_E4_DONE). Before each GPU step it waits up to 30 min for the GPU to be free of other
# python processes, else stops.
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
       --agg-tau 0.2 --speed-skip-current --step-pos-weight "${POSW[@]}"
       --step-weight 1 --step-metrics collision ttc)
NAME=ps_safety
step() { echo "=== $1 ($(date "+%F %T"))"; }

gpu_free() {   # no python compute process on the GPU (the desktop's gnome-remote-desktop-daemon is always listed)
  ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python
}
wait_gpu() {
  local waited=0
  until gpu_free; do
    [ $waited -ge 1800 ] && { step "GPU busy for 30 min before $1, stopping"; nvidia-smi; exit 1; }
    sleep 60; waited=$((waited + 60))
  done
}

step "waiting for runs/PS_E4_DONE"
while [ ! -f runs/PS_E4_DONE ]; do sleep 60; done

for s in 1 2; do
  wait_gpu "training seed $s"
  step "train $NAME seed $s"
  python -m diffusion_planner.scorer.train "${TRAIN[@]}" --seed $s --out runs/$NAME/seed$s \
    > runs/${NAME}_seed$s.log 2>&1 || { echo "    training seed $s failed"; tail -20 runs/${NAME}_seed$s.log; exit 1; }
  grep -E "^\[train\] best" runs/${NAME}_seed$s.log
done

for s in 1 2; do
  wait_gpu "closed loop seed $s"
  step "closed loop $NAME seed $s"
  K=16 NOISE=1.5 SEED=$s SELECTOR=verifier_ep_cv VERIFIER_TAG=$NAME VERIFIER_RAW=computed \
    VERIFIER_CKPT=runs/$NAME/seed$s/best.pt \
    bash scripts/run_sim.sh dp_k test14-hard-100 nr "~callback.simulation_log_callback" > runs/${NAME}_cl_seed$s.log 2>&1
  echo "    exit $? | $(grep -hE "Number of (successful|failed) simulations" runs/${NAME}_cl_seed$s.log | sed "s/.*INFO.*}  //" | tr "\n" " ")"
done

step "summary"
python scripts/summarize_results.py --split test14-hard-100 --csv runs/e5_runs.csv --seeds-csv runs/e5_seeds.csv \
  > runs/e5_summary.txt 2>&1
grep -E "verifier_ep_cv_(ps_safety|s1ep)|pdm_sl_noise1.5 " runs/e5_summary.txt | head -20
step "all done"; touch runs/PS_E5_DONE
