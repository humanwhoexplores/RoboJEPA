#!/bin/bash
# Two-step chain experiments (robojepa.v6.chain_exp) with DINOv2-small, ahead of the rest of the encoder sweep:
# waits for gen_v6.chains, pauses scripts/v6/main.sh after its current job, runs the chain chain, restarts main.sh.
#   nohup setsid scripts/v6/chains_queue.sh >> runs_v6/chains_queue.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python; E=${E:-dinov2_s}; O=runs_v6/$E
until grep -q CHAINS_DONE runs_v6/chains.log 2>/dev/null; do sleep 300; done
echo "=== chains generated $(date +%T); pausing the encoder sweep after its current job"
for p in $(pgrep -f "^/bin/bash scripts/v6/main.sh"); do kill $p; done
while pgrep -f "^.venv/bin/python -m robojepa.v[46]\.(oracle|pilot|features)" >/dev/null; do sleep 60; done
echo "=== sweep paused $(date +%T)"
run() {  # name mode args...
  if grep -q "^=== CHAIN_DONE" $O/$1.log 2>/dev/null; then echo "=== $E/$1 already done"; return; fi
  echo "=== $E/$1 start $(date +%T)"
  $PY -m robojepa.v6.chain_exp $2 --encoder $E "${@:3}" --out $O/$1 >> $O/$1.log 2>&1
  echo "=== $E/$1 exit $? $(date +%T)"; grep -E "^(val|test_id) / (all|two_part|only_by_plan|within_plans)" $O/$1.log
}
grep -q CHAINS_BUILD_DONE $O/chains_build.log 2>/dev/null || $PY -m robojepa.v6.chain_exp build --encoder $E >> $O/chains_build.log 2>&1 || { echo "=== build FAILED"; exit 1; }
run c_oracle oracle
run c_direct direct
run c_pred predictor --scorer $O/c_oracle/scorer.pt
run c_ft scorer_ft --scorer $O/c_oracle/scorer.pt --predictor $O/c_pred/model.pt
echo "=== chains done $(date +%T); resuming the encoder sweep"
nohup setsid scripts/v6/main.sh >> runs_v6/main.log 2>&1 < /dev/null &
