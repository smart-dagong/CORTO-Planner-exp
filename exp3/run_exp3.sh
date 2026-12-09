#!/usr/bin/env bash
set -e
source ~/corto_ws/devel/setup.bash

SUMMARY="$HOME/corto_ws/exp3/results/summary.csv"
echo "scenario,planner,seed,success,flight_time,avg_speed,clearance,online_t_ms" > "$SUMMARY"

SCENARIOS=("sparse" "medium" "dense")
NSWEEP=16   # m = 15（也可改为 7 测试 m = 6）

for sc in "${SCENARIOS[@]}"; do
  for seed in $(seq 0 9); do
    map="$HOME/corto_ws/exp3/maps/${sc}_${seed}.json"
    traj="$HOME/corto_ws/exp3/logs/${sc}_ours_${seed}.csv"
    tag="${sc},ours,${seed}"
    echo ">>> [EXP3] Running ${sc} | ours (vmax=10, amax=5, n_sweep=${NSWEEP}) | seed=${seed}"
    timeout 90 roslaunch planner exp3.launch \
      use_rviz:=false \
      map_file:="$map" \
      n_sweep:="$NSWEEP" \
      max_vel:=10.0 \
      max_acc:=5.0 \
      summary_csv:="$SUMMARY" \
      traj_csv:="$traj" \
      exp_tag:="$tag" || echo "!!! Timeout/Error on ${tag}"
  done
done
echo "All 30 EXP3 runs finished! Summary saved to $SUMMARY"
