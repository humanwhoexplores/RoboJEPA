#!/bin/bash
# DINOv3 ViT-B v7: JEPA (frozen and fine-tuned scorer), then the direct model's final eval from its saved checkpoint
# (its first final eval hung for 26 h under memory pressure). Feature frames are kept.
#   nohup setsid scripts/v7/dinov3_finish.sh >> runs_v7/upgrade.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python
E=dinov3_b; O=runs_v7/$E
done_() { grep -q "^=== V7_DONE" $1 2>/dev/null; }
run() { local n=$1 lim=$2; shift 2
  if done_ $O/$n.log; then echo "=== $O/$n already done"; return; fi
  echo "=== $O/$n start $(date +%T)"
  timeout $lim $PY -m robojepa.v7.exp $1 --encoder $E "${@:2}" --out $O/$n >> $O/$n.log 2>&1
  echo "=== $O/$n exit $? $(date +%T)"; grep -E "^(val|test_id) / (all|one_step|two_step) " $O/$n.log; }
run pred 4h predictor --scorer $O/oracle/scorer.pt
run ft 4h scorer_ft --scorer $O/oracle/scorer.pt --predictor $O/pred/model.pt
run direct 1h direct --eval_only
echo "=== dinov3 done $(date +%T)"
