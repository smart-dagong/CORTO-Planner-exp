#!/usr/bin/env bash
set -e
source ~/corto_ws/devel/setup.bash

MODE="${1:-fixed}"   # fixed (Protocol A, default) or random (Protocol B)
BASE="$HOME/corto_ws/exp_v2"
RES="$BASE/results"
mkdir -p "$RES"

OUT_CSV="$RES/table1_${MODE}.csv"
rm -f "$OUT_CSV"

# Ensure roscore is running
STARTED_ROSCORE=0
if ! rostopic list >/dev/null 2>&1; then
  roscore >/tmp/roscore_v2_t1.log 2>&1 &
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
  echo ">>> [Table I - Protocol A] Running 10 trials each on fixed Sparse / Official Medium / Dense maps..."
  rosrun planner bench_table1_corridor \
    _map_file:="$BASE/maps_fixed/sparse_bench.json" \
    _density:=sparse _runs:=10 _trial_offset:=0 \
    _out_csv:="$OUT_CSV" \
    _export_vis_json:="$RES/fig4a_sparse.json"

  rosrun planner bench_table1_corridor \
    _map_file:="$BASE/maps_fixed/medium_bench.json" \
    _density:=medium _runs:=10 _trial_offset:=0 \
    _out_csv:="$OUT_CSV" \
    _export_vis_json:="$RES/fig4a_medium.json"

  rosrun planner bench_table1_corridor \
    _map_file:="$BASE/maps_fixed/dense_bench.json" \
    _density:=dense _runs:=10 _trial_offset:=0 \
    _out_csv:="$OUT_CSV" \
    _export_vis_json:="$RES/fig4a_dense.json"
else
  echo ">>> [Table I - Protocol B] Running 1 trial on each of 30 zero-overlap random maps..."
  for sc in sparse medium dense; do
    for seed in $(seq 0 9); do
      vis_arg=""
      if [ "$seed" -eq 0 ]; then
        vis_arg="_export_vis_json:=$RES/fig4a_${sc}_random.json"
      fi
      rosrun planner bench_table1_corridor \
        _map_file:="$BASE/maps_random/${sc}_${seed}.json" \
        _density:="$sc" _runs:=1 _trial_offset:="$seed" \
        _out_csv:="$OUT_CSV" $vis_arg
    done
  done
fi

echo "Done! Table I raw CSV saved to $OUT_CSV"
