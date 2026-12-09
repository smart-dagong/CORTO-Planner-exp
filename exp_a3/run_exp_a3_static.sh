#!/usr/bin/env bash
# 创新点 A3 静态多拓扑候选走廊决策对比实验脚本
# 用法：
#   bash run_exp_a3_static.sh fixed    # 在 3 张固定基准图上各跑 20 次配对多拓扑决策试验
#   bash run_exp_a3_static.sh random   # 在 30 张零重叠随机图上各跑 2 次配对决策试验
set -e
source ~/corto_ws/devel/setup.bash

MODE="${1:-fixed}"
MAP_BASE="$HOME/corto_ws/exp_v2"
BASE="$HOME/corto_ws/exp_a3"
RES="$BASE/results"
mkdir -p "$RES"

OUT_CSV="$RES/a3_static_${MODE}.csv"
rm -f "$OUT_CSV"

STARTED_ROSCORE=0
if ! rostopic list >/dev/null 2>&1; then
  roscore >/tmp/roscore_a3_static.log 2>&1 &
  ROSCORE_PID=$!
  STARTED_ROSCORE=1
  sleep 2
fi

cleanup() {
  if [ "$STARTED_ROSCORE" -eq 1 ]; then
    kill "$ROSCORE_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ "$MODE" = "fixed" ]; then
  echo ">>> [A3 Static - fixed] Paired topological corridor selection (Baseline vs A3_Full)..."
  for sc in sparse medium dense; do
    rosrun planner bench_a3_selection \
      _map_file:="$MAP_BASE/maps_fixed/${sc}_bench.json" \
      _density:="$sc" _runs:=20 _trial_offset:=0 \
      _n_segments:=6 _max_vel:=10.0 _max_acc:=5.0 \
      _out_csv:="$OUT_CSV" \
      _export_vis_json:="$RES/a3_vis_${sc}_fixed.json"
  done
else
  echo ">>> [A3 Static - random] Paired topological selection on 30 zero-overlap random maps..."
  for sc in sparse medium dense; do
    for seed in $(seq 0 9); do
      vis_arg=""
      if [ "$seed" -eq 0 ]; then
        vis_arg="_export_vis_json:=$RES/a3_vis_${sc}_random.json"
      fi
      rosrun planner bench_a3_selection \
        _map_file:="$MAP_BASE/maps_random/${sc}_${seed}.json" \
        _density:="$sc" _runs:=2 _trial_offset:="$((seed * 2))" \
        _n_segments:=6 _max_vel:=10.0 _max_acc:=5.0 \
        _out_csv:="$OUT_CSV" $vis_arg
    done
  done
fi

echo "Done! A3 static selection CSV saved to: $OUT_CSV"
