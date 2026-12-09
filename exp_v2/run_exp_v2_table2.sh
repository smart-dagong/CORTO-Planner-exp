#!/usr/bin/env bash
set -e
source ~/corto_ws/devel/setup.bash

MODE="${1:-fixed}"   # fixed (Protocol A, default) or random (Protocol B)
BASE="$HOME/corto_ws/exp_v2"
LOG_DIR="$BASE/logs_t2_${MODE}"
RES_DIR="$BASE/results"
mkdir -p "$LOG_DIR" "$RES_DIR"

SUMMARY="$RES_DIR/table2_${MODE}_raw.csv"
echo "scenario,method,seed,success,flight_time,avg_speed,clearance,com_time_ms" > "$SUMMARY"

SCENARIOS=("sparse" "medium" "dense")
METHODS=("Global:2" "Ours_m6:7" "Ours_m15:16")

for sc in "${SCENARIOS[@]}"; do
  for item in "${METHODS[@]}"; do
    method="${item%%:*}"
    nsweep="${item##*:}"
    for seed in $(seq 0 9); do
      if [ "$MODE" = "fixed" ]; then
        map="$BASE/maps_fixed/${sc}_bench.json"
      else
        map="$BASE/maps_random/${sc}_${seed}.json"
      fi
      traj="$LOG_DIR/${sc}_${method}_${seed}.csv"
      tag="${sc},${method},${seed}"
      echo ">>> [V2-TableII ${MODE}] ${sc} | ${method} (n_sweep=${nsweep}) | run=${seed}"
      timeout 90 roslaunch planner exp_v2.launch \
        use_rviz:=false \
        map_file:="$map" \
        use_json_endpoints:=true \
        n_sweep:="$nsweep" \
        max_vel:=5.0 \
        max_acc:=5.0 \
        planning_horizon:=14.0 \
        stitch_tolerance:=1.5 \
        goal_tolerance:=0.35 \
        fix_socp_v2:=true \
        decouple_prune_bins:=true \
        fixed_prune_bins:=10 \
        summary_csv:="$SUMMARY" \
        traj_csv:="$traj" \
        exp_tag:="$tag" || echo "!!! Timeout/Error on ${tag}"
    done
  done
done

echo "All 90 V2 Table II runs (${MODE}) finished! Summary: $SUMMARY"
