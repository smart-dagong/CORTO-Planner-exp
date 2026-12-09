#!/usr/bin/env bash
# 创新点 A2 静态走廊配对对比与消融实验脚本
# 用法：
#   bash run_exp_a2_static.sh fixed    # 在 3 张固定基准图上各跑 10 次配对试验（共 30*2*4 = 240 组）
#   bash run_exp_a2_static.sh random   # 在 30 张零重叠随机图上各跑 1 次配对试验
set -e
source ~/corto_ws/devel/setup.bash

MODE="${1:-fixed}"
MAP_BASE="$HOME/corto_ws/exp_v2"
BASE="$HOME/corto_ws/exp_a2"
RES="$BASE/results"
mkdir -p "$RES"

OUT_CSV="$RES/a2_static_${MODE}.csv"
rm -f "$OUT_CSV"

STARTED_ROSCORE=0
if ! rostopic list >/dev/null 2>&1; then
  roscore >/tmp/roscore_a2_static.log 2>&1 &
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
  echo ">>> [A2 Static - fixed] Paired ablation (Baseline / A2_Init / A2_LogDet / A2_Full, m=6 & m=15)..."
  for sc in sparse medium dense; do
    rosrun planner bench_a2_corridor \
      _map_file:="$MAP_BASE/maps_fixed/${sc}_bench.json" \
      _density:="$sc" _runs:=10 _trial_offset:=0 \
      _out_csv:="$OUT_CSV" \
      _export_vis_json:="$RES/a2_vis_${sc}_fixed.json"
  done
else
  echo ">>> [A2 Static - random] Paired ablation on 30 zero-overlap random maps..."
  for sc in sparse medium dense; do
    for seed in $(seq 0 9); do
      vis_arg=""
      if [ "$seed" -eq 0 ]; then
        vis_arg="_export_vis_json:=$RES/a2_vis_${sc}_random.json"
      fi
      rosrun planner bench_a2_corridor \
        _map_file:="$MAP_BASE/maps_random/${sc}_${seed}.json" \
        _density:="$sc" _runs:=1 _trial_offset:="$seed" \
        _out_csv:="$OUT_CSV" $vis_arg
    done
  done
fi

echo "Done! A2 static benchmark CSV saved to: $OUT_CSV"
