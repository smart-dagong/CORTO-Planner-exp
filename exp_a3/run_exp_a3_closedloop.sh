#!/usr/bin/env bash
# 创新点 A3 闭环飞行对比与消融实验脚本（baseline / bottleneck / hysteresis / full）
# 用法：
#   bash run_exp_a3_closedloop.sh fixed 10.0 7     # 高速 m=6（主验证：瓶颈安全与拓扑稳定）
#   bash run_exp_a3_closedloop.sh fixed 5.0 7      # 中速 m=6
set -e
source ~/corto_ws/devel/setup.bash

MODE="${1:-fixed}"     # fixed 或 random
MAX_VEL="${2:-10.0}"   # 10.0 或 5.0
NSWEEP="${3:-7}"       # 7 (m=6) 或 16 (m=15)

MAP_BASE="$HOME/corto_ws/exp_v2"
BASE="$HOME/corto_ws/exp_a3"
TAG_STR="${MODE}_v${MAX_VEL%.*}_ns${NSWEEP}"
LOG_DIR="$BASE/logs_cl_${TAG_STR}"
RES_DIR="$BASE/results"
mkdir -p "$LOG_DIR" "$RES_DIR"

SUMMARY="$RES_DIR/a3_closedloop_${TAG_STR}_raw.csv"
echo "scenario,method,seed,success,flight_time,avg_speed,clearance,com_time_ms,topo_switches,stitch_rejects,avg_sel_min_r,avg_sel_vol,path_length,ctrl_smoothness" > "$SUMMARY"

SCENARIOS=("sparse" "medium" "dense")
METHODS=("baseline" "bottleneck" "hysteresis" "full")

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
      echo ">>> [A3 Closed-Loop ${TAG_STR}] ${sc} | mode=${m} | run=${seed}"
      timeout 90 roslaunch planner exp_a3.launch \
        use_rviz:=false \
        map_file:="$map" \
        use_json_endpoints:=true \
        a3_mode:="$m" \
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

echo "Done! A3 closed-loop summary saved to: $SUMMARY"
