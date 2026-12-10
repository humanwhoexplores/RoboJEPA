#!/bin/bash
# v7 scorer upgrade, then the encoder sweep with the chosen recipe.
#   1. DINOv2-small oracle variants: listwise decision loss (base size), big (BCE only; listwise + big dropped: listwise overfits).
#   2. The recipe with the best val top-1 (old oracle included) is used for direct, JEPA ft (and pred for new
#      encoders) on dinov2_s, then vjepa2_l, vjepa21_g (and dinov3 if its features can be built).
#   nohup setsid scripts/v7/upgrade.sh >> runs_v7/upgrade.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python
ENCODERS=${ENCODERS:-"vjepa2_l vjepa21_g"}
done_() { grep -q "^=== V7_DONE" $1 2>/dev/null; }
run() {  # dir name mode args...
  local O=$1 n=$2; shift 2
  if done_ $O/$n.log; then echo "=== $O/$n already done"; return; fi
  echo "=== $O/$n start $(date +%T)"
  $PY -m robojepa.v7.exp $1 --encoder $E "${@:2}" --out $O/$n >> $O/$n.log 2>&1
  echo "=== $O/$n exit $? $(date +%T)"; grep -E "^(val|test_id) / (all|one_step|two_step) " $O/$n.log
}
E=dinov2_s; O=runs_v7/$E
run $O oracle_list oracle --list_w 1
run $O oracle_big oracle --size big --accum 2
best=$($PY -c "
import json
r = {n: json.load(open(f'$O/{n}/results.json'))['val']['all']['top1'] for n in ['oracle', 'oracle_list', 'oracle_big']}
print(max(r, key=r.get))")
case $best in
  oracle) R=() ; T="" ;;
  oracle_list) R=(--list_w 1) ; T=_list ;;
  oracle_big) R=(--size big --accum 2) ; T=_big ;;
esac
echo "=== recipe: $best (${R[*]})"
if [ -n "$T" ]; then
  run $O direct$T direct "${R[@]}"
  run $O ft$T scorer_ft "${R[@]}" --scorer $O/oracle$T/scorer.pt --predictor $O/pred/model.pt
fi
for E in $ENCODERS; do
  O=runs_v7/$E; mkdir -p $O
  if ! grep -q V7_BUILD_DONE $O/build.log 2>/dev/null; then
    echo "=== $E build start $(date +%T)"
    $PY -m robojepa.v7.exp build --encoder $E >> $O/build.log 2>&1 || { echo "=== $E build FAILED"; continue; }
  fi
  run $O oracle$T oracle "${R[@]}"
  run $O direct$T direct "${R[@]}"
  run $O pred predictor --scorer $O/oracle$T/scorer.pt "${R[@]}"
  run $O ft$T scorer_ft "${R[@]}" --scorer $O/oracle$T/scorer.pt --predictor $O/pred/model.pt
  if done_ $O/ft$T.log; then rm -f features_v7/$E/*_z.npy && echo "=== $E v7 feature frames deleted (rebuildable)"; fi
done
echo "=== all done $(date +%T)"
