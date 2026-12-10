#!/bin/bash
# v7 (balanced single + two-step pools): JEPA vs direct with DINOv2-small first, then the encoder sweep.
# Waits for gen_v7; crash-safe (finished runs are skipped). Large encoders' v7 feature caches (43-70 GB) are
# deleted after their runs to fit the disk; rebuild with `python -m robojepa.v7.exp build --encoder E`.
#   nohup setsid scripts/v7/main.sh >> runs_v7/main.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python
ENCODERS=${ENCODERS:-"dinov2_s vjepa2_l dinov2_l vjepa21_g"}
until grep -q V7_DONE runs_v7/gen.log 2>/dev/null; do sleep 300; done
run() {  # name mode args...
  if grep -q "^=== V7_DONE" $O/$1.log 2>/dev/null; then echo "=== $E/$1 already done"; return; fi
  echo "=== $E/$1 start $(date +%T)"
  $PY -m robojepa.v7.exp $2 --encoder $E "${@:3}" --out $O/$1 >> $O/$1.log 2>&1
  echo "=== $E/$1 exit $? $(date +%T)"; grep -E "^(val|test_id) / (all|one_step|two_step|within_plans) " $O/$1.log
}
for E in $ENCODERS; do
  O=runs_v7/$E; mkdir -p $O
  if ! grep -q V7_BUILD_DONE $O/build.log 2>/dev/null; then
    echo "=== $E build start $(date +%T)"
    $PY -m robojepa.v7.exp build --encoder $E >> $O/build.log 2>&1 || { echo "=== $E build FAILED"; continue; }
  fi
  run oracle oracle
  run direct direct
  run pred predictor --scorer $O/oracle/scorer.pt
  run ft scorer_ft --scorer $O/oracle/scorer.pt --predictor $O/pred/model.pt
  if [ "$E" != dinov2_s ] && grep -q "^=== V7_DONE" $O/ft.log 2>/dev/null; then
    rm -f features_v7/$E/*_z.npy && echo "=== $E v7 feature frames deleted (rebuildable)"
  fi
done
echo "=== all done $(date +%T)"
