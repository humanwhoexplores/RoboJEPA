#!/bin/bash
# One more seed of the balanced 706-scene runs, predictor included. Safe to re-run after a crash.
#   nohup setsid scripts/v7/balanced_seed.sh 1 >> runs_v7b/seed1.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
N=${1:?seed}; PY=.venv/bin/python; E=dinov2_s; F=features_v7x/$E; O=runs_v7b/$E/seed$N
mkdir -p $O
[ -f $F/train_extra.npz ] || { echo "=== extra goals missing"; exit 1; }
run() { local n=$1; shift
  if grep -q "^=== V7_DONE" $O/$n.log 2>/dev/null; then echo "=== $n already done"; return; fi
  echo "=== $n start $(date +%T)"
  timeout 5h $PY -m robojepa.v7.exp "$@" --encoder $E --feat $F --seed $N --out $O/$n >> $O/$n.log 2>&1
  echo "=== $n exit $? $(date +%T)"
  grep -q "^=== V7_DONE" $O/$n.log || { echo "=== STOPPED: $n did not finish"; exit 1; }
  grep -E "^(val|test_id) / (all|one_step|two_step) " $O/$n.log; }
run oracle oracle --balanced
run direct direct --balanced
run pred predictor --scorer $O/oracle/scorer.pt
run ft scorer_ft --balanced --scorer $O/oracle/scorer.pt --predictor $O/pred/model.pt
echo "=== seed $N done $(date +%T)"
