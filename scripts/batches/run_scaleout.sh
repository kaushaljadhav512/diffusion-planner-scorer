#!/usr/bin/env bash
# Scale-out of ps_safety against vanilla DP (pdm_sl's runs exist): K = 16, noise 1.5 for ps_safety, seeds 0-2.
#   1. ps_safety, reactive, Test14-hard-100
#   2. ps_safety, non-reactive and reactive, full Test14-hard (272 scenarios)
#   3. vanilla DP (first, noise 0.5), non-reactive and reactive, full Test14-hard
# Before each simulation it waits up to 30 min for the GPU to be free of other python processes, else stops.
set -u
cd ~/IDL_project/dps-per-step
eval "$(~/miniforge3/bin/conda shell.bash hook)"; conda activate diffusion_planner; source setup/config.env
export PYTHONPATH=$PWD
step() { echo "=== $1 ($(date "+%F %T"))"; }
gpu_free() { ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python; }
wait_gpu() {
  local waited=0
  until gpu_free; do
    [ $waited -ge 1800 ] && { step "GPU busy for 30 min before $1, stopping"; nvidia-smi; exit 1; }
    sleep 60; waited=$((waited + 60))
  done
}
report() { echo "    exit $1 | $(grep -hE "Number of (successful|failed) simulations" "$2" | sed "s/.*INFO.*}  //" | tr "\n" " ")"; }

safety() {   # split challenge seed
  local log=runs/scaleout_ps_safety_$1_$2_seed$3.log
  wait_gpu "ps_safety $1 $2 seed $3"; step "ps_safety $1 $2 seed $3"
  K=16 NOISE=1.5 SEED=$3 SELECTOR=verifier_ep_cv VERIFIER_TAG=ps_safety VERIFIER_RAW=computed \
    VERIFIER_CKPT=runs/ps_safety/seed$3/best.pt \
    bash scripts/run_sim.sh dp_k "$1" "$2" "~callback.simulation_log_callback" > $log 2>&1
  report $? $log
}
vanilla() {  # split challenge seed
  local log=runs/scaleout_vanilla_$1_$2_seed$3.log
  wait_gpu "vanilla $1 $2 seed $3"; step "vanilla $1 $2 seed $3"
  K=16 NOISE=0.5 SEED=$3 SELECTOR=first \
    bash scripts/run_sim.sh dp_k "$1" "$2" "~callback.simulation_log_callback" > $log 2>&1
  report $? $log
}

for s in 0 1 2; do safety test14-hard-100 r $s; done
for ch in nr r; do for s in 0 1 2; do safety test14-hard $ch $s; done; done
for ch in nr r; do for s in 0 1 2; do vanilla test14-hard $ch $s; done; done

step "summary"
python scripts/summarize_results.py --split test14-hard-100 --csv runs/scaleout_100_runs.csv \
  --seeds-csv runs/scaleout_100_seeds.csv > runs/scaleout_100_summary.txt 2>&1
python scripts/summarize_results.py --split test14-hard --csv runs/scaleout_full_runs.csv \
  --seeds-csv runs/scaleout_full_seeds.csv > runs/scaleout_full_summary.txt 2>&1
step "all done"; touch runs/SCALEOUT_DONE
