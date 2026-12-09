#!/usr/bin/env bash
set -e
source ~/corto_ws/devel/setup.bash

SUMMARY="$HOME/corto_ws/exp2/results/summary.csv"
echo "scenario,method,seed,success,flight_time,avg_speed,clearance,com_time_ms" > "$SUMMARY"

SCENARIOS=("sparse" "medium" "dense")
# 走廊方法 -> n_sweep 值（m = n_sweep - 1）
METHODS=("Global:2" "Ours_m6:7" "Ours_m15:16")

for sc in "${SCENARIOS[@]}"; do
  for item in "${METHODS[@]}"; do
    method="${item%%:*}"
    nsweep="${item##*:}"
    for seed in $(seq 0 9); do
      map="$HOME/corto_ws/exp2/maps/${sc}_${seed}.json"
      traj="$HOME/corto_ws/exp2/logs/${sc}_${method}_${seed}.csv"
      tag="${sc},${method},${seed}"
      echo ">>> Running ${sc} | ${method} (n_sweep=${nsweep}) | seed=${seed}"
      # 单次最长等待 90s，防止极端情况下首帧规划失败卡死
      timeout 90 roslaunch planner exp2.launch \
        use_rviz:=false \
        map_file:="$map" \
        n_sweep:="$nsweep" \
        summary_csv:="$SUMMARY" \
        traj_csv:="$traj" \
        exp_tag:="$tag" || echo "!!! Timeout/Error on ${tag}"
    done
  done
done
echo "All 90 runs finished! Summary saved to $SUMMARY"
