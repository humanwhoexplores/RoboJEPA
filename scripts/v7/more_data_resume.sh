#!/bin/bash
# Training stages of more_data.sh (features already built). Safe to re-run after a crash: finished stages are skipped
# and a stage with a resume.pt continues from its last validation.
#   nohup setsid scripts/v7/more_data_resume.sh >> runs_v7x/more_data.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python; E=dinov2_s; F=features_v7x/$E; O=runs_v7x/$E
[ -f $F/train_done ] || { echo "=== features missing"; exit 1; }
run() { local n=$1; shift
  if grep -q "^=== V7_DONE" $O/$n.log 2>/dev/null; then echo "=== $n already done"; return; fi
  echo "=== $n start $(date +%T)"
  timeout 5h $PY -m robojepa.v7.exp "$@" --encoder $E --feat $F --out $O/$n >> $O/$n.log 2>&1
  local rc=$?; echo "=== $n exit $rc $(date +%T)"
  grep -q "^=== V7_DONE" $O/$n.log || { echo "=== STOPPED: $n did not finish"; exit 1; }
  grep -E "^(val|test_id) / (all|one_step|two_step) " $O/$n.log; }
run oracle oracle
run direct direct
run pred predictor --scorer $O/oracle/scorer.pt
run ft scorer_ft --scorer $O/oracle/scorer.pt --predictor $O/pred/model.pt
echo "=== more_data done $(date +%T)"
