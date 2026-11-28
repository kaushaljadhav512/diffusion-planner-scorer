#!/usr/bin/env bash
# Clean selection timing: single-worker closed-loop sims, same 10 scenarios (test14-hard-100, SMOKE=10), NR, seed 0.
cd ~/IDL_project/diffusion-planner-scorer
eval "$(~/miniforge3/bin/conda shell.bash hook)"; conda activate diffusion_planner; source setup/config.env
W6=../dps-timestep-verifier/runs/w6_timestep/seed0/best.pt
S1=../dps-step-lane-features/runs/s1_step_lane_scalars/seed0/best.pt
S1EP=../dps-true-e/runs/s1_ep_cv/seed0/best.pt
check() {
  others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v gnome-remote-desktop)
  if [ -n "$others" ]; then echo "ABORT: GPU busy: $others"; exit 1; fi
  echo "    gpu free, load $(cut -d" " -f1 /proc/loadavg)"
}
run() {  # K, env..., label
  local K=$1; shift; local label=${@: -1}; set -- "${@:1:$(($#-1))}"
  check; echo "=== $label K=$K $(date +%T)"
  env THREADS=1 SMOKE=10 K=$K NOISE=1.5 SEED=0 "$@" bash scripts/run_sim.sh dp_k test14-hard-100 nr "~callback.simulation_log_callback" \
    > runs/timing/${label}_k$K.log 2>&1
  echo "    exit $? | $(grep -hE "Number of (successful|failed) simulations" runs/timing/${label}_k$K.log | sed "s/.*INFO.*}  //" | tr "\n" " ")"
}
for K in 16 4 64; do
  run $K SELECTOR=pdm_sl pdm_sl
  run $K SELECTOR=verifier_ep_cv VERIFIER_TAG=s1ept VERIFIER_RAW=computed VERIFIER_CKPT=$S1EP s1ep
  if [ $K = 16 ]; then
    run $K SELECTOR=first first
    run $K SELECTOR=verifier VERIFIER_TAG=w6t VERIFIER_CKPT=$W6 w6
    run $K SELECTOR=verifier VERIFIER_TAG=s1t VERIFIER_CKPT=$S1 s1
  fi
done
echo "=== all done $(date +%T)"; touch runs/timing/DONE
