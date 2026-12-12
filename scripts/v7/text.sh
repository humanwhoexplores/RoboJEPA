#!/bin/bash
# v7 text-encoder study: DINOv2-small oracle (seed 0) with newer frozen instruction encoders in place of T5-base.
# Waits for any running v7 job first (the GPU is not shared).
#   nohup setsid scripts/v7/text.sh >> runs_v7/text.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python
E=dinov2_s; O=runs_v7/$E
while pgrep -f "^.venv/bin/python -m robojepa.v7.exp" > /dev/null; do sleep 60; done
for T in ${TEXTS:-qwen3emb_06b harrier_06b qwen3emb_4b}; do
  n=oracle_$T
  if grep -q "^=== V7_DONE" $O/$n.log 2>/dev/null; then echo "=== $n already done"; continue; fi
  echo "=== $n start $(date +%T)"
  timeout 6h $PY -m robojepa.v7.exp oracle --encoder $E --text $T --out $O/$n >> $O/$n.log 2>&1
  echo "=== $n exit $? $(date +%T)"; grep -E "^(val|test_\w+) / (all|two_step) " $O/$n.log
done
echo "=== text done $(date +%T)"
