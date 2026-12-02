#!/usr/bin/env bash
# Closed-loop runs behind the README demo videos: each showcase scenario of Test14-hard, at seed 0, driven by vanilla DP,
# pdm_sl and ps_safety with recording selectors (scripts/viz/record_selectors.py). Records go to
# $OUT/<token>/<selector>/record.pkl; render them with scripts/viz/render_demo.py.
#
#   bash scripts/viz/run_demo_sims.sh                  # all scenarios below
#   ONLY=a2fc81fb19985d60 SELECTORS=vanilla bash scripts/viz/run_demo_sims.sh
#
# Scenarios: ps_safety beats vanilla DP on all 3 seeds of the full Test14-hard runs (2026-11-30).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD:$PWD/scripts/viz${PYTHONPATH:+:$PYTHONPATH}"
OUT="${OUT:-$PWD/runs/demo}"
SELECTORS="${SELECTORS:-vanilla pdm_sl ps_safety}"
SCENARIOS=(
  "a2fc81fb19985d60 nr high_lateral_acceleration"
  "0d3490827eb45df7 nr following_lane_with_lead"
  "067d36d6568657f4 r starting_left_turn"
  "d417ec1ee7295c5f r waiting_for_pedestrian_to_cross"
)
FILTERS=diffusion_planner/config/scenario_filter

for entry in "${SCENARIOS[@]}"; do
  read -r token challenge type <<< "$entry"
  [ -z "${ONLY:-}" ] || [ "$ONLY" = "$token" ] || continue
  # One-scenario filter: test14-hard's settings with this token and type
  python - "$FILTERS/test14-hard.yaml" "$FILTERS/demo-$token.yaml" "$token" "$type" <<'EOF'
import sys, yaml
src, dst, token, kind = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg["scenario_types"], cfg["scenario_tokens"] = [kind], [token]
with open(dst, "w") as f:
    f.write("# One Test14-hard scenario for the demo videos; written by scripts/viz/run_demo_sims.sh.\n")
    yaml.safe_dump(cfg, f, sort_keys=False)
EOF
  for sel in $SELECTORS; do
    echo "=== $token ($challenge, $type): $sel"
    case "$sel" in
      vanilla)   env=(NOISE=0.5 SELECTOR=first SELECTOR_TARGET_OVERRIDE=record_selectors.RecordFirst) ;;
      pdm_sl)    env=(NOISE=1.5 SELECTOR=pdm_sl SELECTOR_TARGET_OVERRIDE=record_selectors.RecordPDMSL) ;;
      ps_safety) env=(NOISE=1.5 SELECTOR=verifier_ep_cv VERIFIER_RAW=computed VERIFIER_TAG=ps_safety
                      VERIFIER_CKPT=results/verifier/ps_safety/best.pt
                      SELECTOR_TARGET_OVERRIDE=record_selectors.RecordVerifierEP) ;;
      *) echo "unknown selector $sel"; exit 1 ;;
    esac
    env K=16 SEED=0 THREADS=1 "${env[@]}" bash scripts/run_sim.sh dp_k "demo-$token" "$challenge" \
      "~callback.simulation_log_callback" "++planner.diffusion_planner_k.selector.out_dir=$OUT/$token/$sel"
  done
done
