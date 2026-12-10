#!/bin/bash
# Balanced-sampling runs (robojepa.v7.balanced) at 706 scenes: oracle, direct, fine-tuned scorer. The predictor uses no
# labels, so runs_v7x's is reused. Safe to re-run after a crash (see more_data_resume.sh).
#   nohup setsid scripts/v7/balanced.sh >> runs_v7b/balanced.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python; E=dinov2_s; F=features_v7x/$E; O=runs_v7b/$E; P=runs_v7x/$E/pred/model.pt
mkdir -p $O/pred
[ -f $F/train_extra.npz ] || { echo "=== extra goals missing"; exit 1; }
run() { local n=$1; shift
  if grep -q "^=== V7_DONE" $O/$n.log 2>/dev/null; then echo "=== $n already done"; return; fi
  echo "=== $n start $(date +%T)"
  timeout 5h $PY -m robojepa.v7.exp "$@" --encoder $E --feat $F --out $O/$n >> $O/$n.log 2>&1
  echo "=== $n exit $? $(date +%T)"
  grep -q "^=== V7_DONE" $O/$n.log || { echo "=== STOPPED: $n did not finish"; exit 1; }
  grep -E "^(val|test_id) / (all|one_step|two_step) " $O/$n.log; }
run oracle oracle --balanced
run direct direct --balanced
run ft scorer_ft --balanced --scorer $O/oracle/scorer.pt --predictor $P
cp -n $P $O/pred/model.pt
run pred predictor --eval_only --scorer $O/oracle/scorer.pt
echo "=== balanced done $(date +%T)"
