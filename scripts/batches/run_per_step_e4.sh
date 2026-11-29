#!/usr/bin/env bash
# Per-step labels, E4: closed loop, seed 0, for the top 3 E3 runs. Waits for the E3 queue (runs/PS_E3_DONE), keeps
# the runs whose best.pt has validation regret <= 0.0197 (S1-EP seed 0), ranks them by collision + TTC pair accuracy
# on mixed samples, and simulates the top 3 one after another (Test14-hard-100, non-reactive, K = 16, noise 1.5).
# Before each simulation it waits up to 30 min for the GPU to be free of other compute processes, else stops.
set -u
cd ~/IDL_project/dps-per-step
eval "$(~/miniforge3/bin/conda shell.bash hook)"; conda activate diffusion_planner; source setup/config.env
export PYTHONPATH=$PWD
RUNS=(ps_tau ps_main ps_main_tau1 ps_w03 ps_w3 ps_safety)
MAX_REGRET=0.0197
TOP=3
step() { echo "=== $1 ($(date "+%F %T"))"; }

step "waiting for runs/PS_E3_DONE"
while [ ! -f runs/PS_E3_DONE ]; do sleep 300; done

step "ranking E3 runs (regret <= $MAX_REGRET, by collision + TTC pair accuracy)"
PICKED=$(python - "$MAX_REGRET" "$TOP" "${RUNS[@]}" <<'EOF'
import json, os, sys
max_regret, top, runs = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
rows = []
for r in runs:
    path = f"runs/{r}/seed0/best_metrics.json"
    if not os.path.exists(path):
        print(f"  {r}: no best_metrics.json, skipped", file=sys.stderr)
        continue
    m = json.load(open(path))
    reg, coll, ttc = m["all/verifier/regret"], m["collision/pair_acc_mixed"], m["ttc/pair_acc_mixed"]
    ok = reg <= max_regret
    print(f"  {r}: epoch {m['epoch']} regret {reg:.4f} collision {coll:.3f} ttc {ttc:.3f} "
          f"drivable {m['drivable/pair_acc']:.3f} {'ok' if ok else 'regret too high'}", file=sys.stderr)
    if ok:
        rows.append((coll + ttc, r))
print(" ".join(r for _, r in sorted(rows, reverse=True)[:top]))
EOF
)
echo "    picked: ${PICKED:-none}"
[ -n "$PICKED" ] || { echo "no run passed the regret guard"; touch runs/PS_E4_DONE; exit 0; }

gpu_free() {   # no python compute process on the GPU (the desktop's gnome-remote-desktop-daemon is always listed)
  ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python
}

for name in $PICKED; do
  waited=0
  until gpu_free; do
    [ $waited -ge 1800 ] && { step "GPU busy for 30 min before $name, stopping"; nvidia-smi; exit 1; }
    sleep 60; waited=$((waited + 60))
  done
  step "closed loop $name seed 0"
  K=16 NOISE=1.5 SEED=0 SELECTOR=verifier_ep_cv VERIFIER_TAG=$name VERIFIER_RAW=computed \
    VERIFIER_CKPT=runs/$name/seed0/best.pt \
    bash scripts/run_sim.sh dp_k test14-hard-100 nr "~callback.simulation_log_callback" > runs/${name}_cl_seed0.log 2>&1
  echo "    exit $? | $(grep -hE "Number of (successful|failed) simulations" runs/${name}_cl_seed0.log | sed "s/.*INFO.*}  //" | tr "\n" " ")"
done

step "summary"
python scripts/summarize_results.py --split test14-hard-100 --csv runs/e4_runs.csv > runs/e4_summary.txt 2>&1
grep -E "verifier_ep_cv|pdm_sl_noise1.5 " runs/e4_summary.txt | head -20
step "all done"; touch runs/PS_E4_DONE
