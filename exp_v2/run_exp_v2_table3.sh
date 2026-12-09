#!/usr/bin/env bash
set -e
source ~/corto_ws/devel/setup.bash

MODE="${1:-fixed}"   # fixed (Protocol A, default) or random (Protocol B)
NSWEEP="${2:-7}"     # default n_sweep=7 (m=6, official planner.launch default); can also test 16 (m=15)
BASE="$HOME/corto_ws/exp_v2"
LOG_DIR="$BASE/logs_t3_${MODE}_ns${NSWEEP}"
RES_DIR="$BASE/results"
mkdir -p "$LOG_DIR" "$RES_DIR"

SUMMARY="$RES_DIR/table3_${MODE}_ns${NSWEEP}_raw.csv"
echo "scenario,planner,seed,success,flight_time,avg_speed,clearance,online_t_ms" > "$SUMMARY"

SCENARIOS=("sparse" "medium" "dense")

for sc in "${SCENARIOS[@]}"; do
  for seed in $(seq 0 9); do
    if [ "$MODE" = "fixed" ]; then
      map="$BASE/maps_fixed/${sc}_bench.json"
    else
      map="$BASE/maps_random/${sc}_${seed}.json"
    fi
    traj="$LOG_DIR/${sc}_ours_${seed}.csv"
    tag="${sc},ours,${seed}"
    echo ">>> [V2-TableIII ${MODE}] ${sc} | ours (vmax=10, amax=5, n_sweep=${NSWEEP}) | run=${seed}"
    timeout 90 roslaunch planner exp_v2.launch \
      use_rviz:=false \
      map_file:="$map" \
      use_json_endpoints:=true \
      n_sweep:="$NSWEEP" \
      max_vel:=10.0 \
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

echo "All 30 V2 Table III runs (${MODE}, n_sweep=${NSWEEP}) finished! Summary: $SUMMARY"
