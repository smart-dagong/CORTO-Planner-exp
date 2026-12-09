#!/usr/bin/env bash
# 创新点 A2 闭环飞行对比实验脚本（Baseline vs A2_Full）
# 用法：
#   bash run_exp_a2_closedloop.sh fixed 5.0 7     # 中速 m=6（Sparse/Medium/Dense 各 10 次）
#   bash run_exp_a2_closedloop.sh fixed 10.0 16   # 高速 m=15
set -e
source ~/corto_ws/devel/setup.bash

MODE="${1:-fixed}"     # fixed 或 random
MAX_VEL="${2:-5.0}"    # 5.0 或 10.0
NSWEEP="${3:-7}"       # 7 (m=6) 或 16 (m=15)

MAP_BASE="$HOME/corto_ws/exp_v2"
BASE="$HOME/corto_ws/exp_a2"
TAG_STR="${MODE}_v${MAX_VEL%.*}_ns${NSWEEP}"
LOG_DIR="$BASE/logs_cl_${TAG_STR}"
RES_DIR="$BASE/results"
mkdir -p "$LOG_DIR" "$RES_DIR"

SUMMARY="$RES_DIR/a2_closedloop_${TAG_STR}_raw.csv"
echo "scenario,method,seed,success,flight_time,avg_speed,clearance,com_time_ms,avg_cor_solve_ms,avg_cor_iters,avg_cor_vol,avg_cor_min_r,path_length" > "$SUMMARY"

SCENARIOS=("sparse" "medium" "dense")
METHODS=("baseline" "full")

for sc in "${SCENARIOS[@]}"; do
  for m in "${METHODS[@]}"; do
    for seed in $(seq 0 9); do
      if [ "$MODE" = "fixed" ]; then
        map="$MAP_BASE/maps_fixed/${sc}_bench.json"
      else
        map="$MAP_BASE/maps_random/${sc}_${seed}.json"
      fi
      traj="$LOG_DIR/${sc}_${m}_${seed}.csv"
      tag="${sc},${m},${seed}"
      echo ">>> [A2 Closed-Loop ${TAG_STR}] ${sc} | mode=${m} | run=${seed}"
      timeout 90 roslaunch planner exp_a2.launch \
        use_rviz:=false \
        map_file:="$map" \
        use_json_endpoints:=true \
        a2_mode:="$m" \
        n_sweep:="$NSWEEP" \
        max_vel:="$MAX_VEL" \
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

echo "Done! A2 closed-loop summary saved to: $SUMMARY"
