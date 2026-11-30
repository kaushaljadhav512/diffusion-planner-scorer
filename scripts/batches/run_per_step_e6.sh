#!/usr/bin/env bash
# Per-step labels, E6 screen: the last point on collisions, on ps_safety's settings (docs/future_directions.md, E6).
#   g_safety  grouped step heads
#   g_all     grouped step heads, per-step loss on all five metrics
#   p_coll1   pairwise collision loss, weight 1
#   p_coll3   pairwise collision loss, weight 3
#   p_both1   pairwise loss on collision and TTC, weight 1
# Seed 0 training (about 2.2 h each); after each, closed loop (Test14-hard-100, non-reactive, K = 16, noise 1.5) of
# best.pt at sampling seeds 0, 1, 2 and best_pair.pt at sampling seed 0. First, ps_safety's seed-0 checkpoint at
# sampling seeds 1 and 2 (tag ps_safety_ck0), the baseline on the same measure.
# Waits until the scale-out and minimum-E queues (tmux scaleout, mine) have exited, and before each GPU step up to
# 30 min for the GPU to be free of other python processes, else stops.
set -u
cd ~/IDL_project/dps-e6
eval "$(~/miniforge3/bin/conda shell.bash hook)"; conda activate diffusion_planner; source setup/config.env
export PYTHONPATH=$PWD
mkdir -p runs
LABELS=~/nuplan/labels/train-labels-2k
EPCV=~/nuplan/labels/train-labels-2k-epcv
STEP=~/nuplan/labels/train-labels-2k-step
POSW=(9.8 5.3 10.8 6.2)   # sqrt(neg / pos) per failure metric, from E2
BASE=(--data $LABELS --labels cv --split-seed 0 --arch timestep --epochs 30 --step-lane scalars
      --progress-mode ep_cv --progress-weight 0 --sidecar $EPCV $STEP
      --agg-tau 0.2 --speed-skip-current --step-pos-weight "${POSW[@]}" --step-weight 1 --seed 0)
SAFETY=(--step-metrics collision ttc)
declare -A RUNS=(
  [g_safety]="${SAFETY[*]} --step-heads grouped"
  [g_all]="--step-heads grouped"
  [p_coll1]="${SAFETY[*]} --pair-weight 1 --pair-metrics collision"
  [p_coll3]="${SAFETY[*]} --pair-weight 3 --pair-metrics collision"
  [p_both1]="${SAFETY[*]} --pair-weight 1 --pair-metrics collision ttc"
)
ORDER=(g_safety p_coll1 g_all p_both1 p_coll3)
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
closed_loop() {  # tag checkpoint sampling-seed
  local log=runs/e6_cl_$1_seed$3.log
  wait_gpu "closed loop $1 seed $3"; step "closed loop $1 sampling seed $3"
  K=16 NOISE=1.5 SEED=$3 SELECTOR=verifier_ep_cv VERIFIER_TAG=$1 VERIFIER_RAW=computed VERIFIER_CKPT=$2 \
    bash scripts/run_sim.sh dp_k test14-hard-100 nr "~callback.simulation_log_callback" > $log 2>&1
  report $? $log
}

step "waiting for the scale-out and minimum-E queues to exit"
while tmux has-session -t scaleout 2>/dev/null || tmux has-session -t mine 2>/dev/null; do sleep 120; done

wait_gpu smoke; step "smoke training (1 epoch, 5% of train scenarios, grouped heads + pair loss)"
python -m diffusion_planner.scorer.train "${BASE[@]}" ${SAFETY[*]} --step-heads grouped --pair-weight 1 \
  --pair-metrics collision ttc --epochs 1 --train-frac 0.05 --out runs/e6_smoke > runs/e6_smoke.log 2>&1 \
  || { echo "smoke training failed"; tail -20 runs/e6_smoke.log; exit 1; }
grep -E "^\[train\]|^\[epoch" runs/e6_smoke.log | tail -3

for s in 1 2; do closed_loop ps_safety_ck0 ../dps-per-step/runs/ps_safety/seed0/best.pt $s; done

for name in "${ORDER[@]}"; do
  wait_gpu "train $name"; step "train $name: ${RUNS[$name]}"
  # shellcheck disable=SC2086
  python -m diffusion_planner.scorer.train "${BASE[@]}" ${RUNS[$name]} --out runs/$name/seed0 \
    > runs/${name}_seed0.log 2>&1 || { echo "    $name failed"; tail -20 runs/${name}_seed0.log; continue; }
  grep -E "^\[train\] best" runs/${name}_seed0.log
  for s in 0 1 2; do closed_loop $name runs/$name/seed0/best.pt $s; done
  [ -f runs/$name/seed0/best_pair.pt ] && closed_loop ${name}_pair runs/$name/seed0/best_pair.pt 0
done

step "summary"
python scripts/summarize_results.py --split test14-hard-100 --csv runs/e6_runs.csv --seeds-csv runs/e6_seeds.csv \
  > runs/e6_summary.txt 2>&1
grep -E "verifier_ep_cv_(g_|p_|ps_safety)" runs/e6_summary.txt | head -40
step "all done"; touch runs/PS_E6_DONE
