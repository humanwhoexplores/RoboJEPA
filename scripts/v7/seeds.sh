#!/bin/bash
# DINOv2-small v7: per-decision results for the seed-0 runs (eval only), then seeds 1 and 2 of all four models,
# for paired tests and seed spread of the JEPA-vs-direct result.
#   nohup setsid scripts/v7/seeds.sh >> runs_v7/seeds.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python
E=dinov2_s
B=runs_v7/$E
ex() { $PY -m robojepa.v7.exp "$@" --encoder $E; }
for r in oracle direct pred ft; do
  [ -f $B/$r/per_decision.json ] && continue
  cp -n $B/$r/results.json $B/$r/results.seed0_train.json
  echo "=== eval $r $(date +%T)"
  case $r in
    oracle) ex oracle --eval_only --out $B/oracle ;;
    direct) ex direct --eval_only --out $B/direct ;;
    pred) ex predictor --eval_only --scorer $B/oracle/scorer.pt --out $B/pred ;;
    ft) ex scorer_ft --eval_only --scorer $B/ft/model.pt --predictor $B/pred/model.pt --out $B/ft ;;
  esac > $B/$r.eval.log 2>&1
  grep -E "^(val|test_id) / all " $B/$r.eval.log
done
for S in 1 2; do
  O=$B/seed$S; mkdir -p $O
  run() { local n=$1; shift
    grep -q "^=== V7_DONE" $O/$n.log 2>/dev/null && return
    echo "=== seed$S/$n start $(date +%T)"
    ex "$@" --seed $S --out $O/$n >> $O/$n.log 2>&1
    echo "=== seed$S/$n exit $? $(date +%T)"; grep -E "^(val|test_id) / all " $O/$n.log; }
  run oracle oracle
  run direct direct
  run pred predictor --scorer $O/oracle/scorer.pt
  run ft scorer_ft --scorer $O/oracle/scorer.pt --predictor $O/pred/model.pt
done
echo "=== seeds done $(date +%T)"
