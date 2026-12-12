#!/bin/bash
# v7 with 2x training scenes: the 358 extra v6 training scenes (600-1199, data/v7_more) added to data/v7's 348.
# val and test splits are unchanged (their feature files are linked from features_v7/dinov2_s), so results compare
# directly with runs_v7/dinov2_s. DINOv2-small + T5-base, seed 0, all four models.
#   nohup setsid scripts/v7/more_data.sh >> runs_v7x/more_data.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python
E=dinov2_s; F=features_v7x/$E; O=runs_v7x/$E
mkdir -p $F $O data/v7x/scenes
until grep -q "^V7_DONE" data/v7_more.log; do
  pgrep -f "gen_v7.generate" > /dev/null || { echo "=== generation stopped without V7_DONE $(date +%T)"; exit 1; }
  sleep 60; done
echo "=== generation done $(date +%T)"
for d in data/v7 data/v7_more; do for f in $d/scenes/*; do ln -sf "$(realpath $f)" data/v7x/scenes/; done; done
echo "=== data/v7x: $(ls data/v7x/scenes/*.json | wc -l) scenes"
for f in features_v7/$E/*; do case $(basename $f) in train_*) ;; *) ln -sf "$(realpath $f)" $F/ ;; esac; done
rm -f $F/train_done
echo "=== build start $(date +%T)"
$PY -m robojepa.v7.exp build --encoder $E --data data/v7x --feat $F >> $O/build.log 2>&1 || { echo "=== build FAILED"; exit 1; }
echo "=== build done $(date +%T)"
run() { local n=$1; shift
  if grep -q "^=== V7_DONE" $O/$n.log 2>/dev/null; then echo "=== $n already done"; return; fi
  echo "=== $n start $(date +%T)"
  timeout 5h $PY -m robojepa.v7.exp "$@" --encoder $E --feat $F --out $O/$n >> $O/$n.log 2>&1
  echo "=== $n exit $? $(date +%T)"; grep -E "^(val|test_id) / (all|one_step|two_step) " $O/$n.log; }
run oracle oracle
run direct direct
run pred predictor --scorer $O/oracle/scorer.pt
run ft scorer_ft --scorer $O/oracle/scorer.pt --predictor $O/pred/model.pt
echo "=== more_data done $(date +%T)"
