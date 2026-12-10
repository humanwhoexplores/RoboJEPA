#!/bin/bash
# v6 encoder comparison: the same scratch JEPA vs direct recipes as v5 (robojepa.v4 oracle / pilot), with the
# frozen encoder swapped. Waits for the regenerated, validated data. Crash-safe: finished steps are skipped,
# so after a kill just start it again.
#
#   nohup setsid scripts/v6/main.sh >> runs_v6/main.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python; R=runs_v6
ENCODERS=${ENCODERS:-"dinov2_s vjepa2_l dinov2_l vjepa21_g"}
until grep -q "VALIDATE_PASSED" $R/gen.log 2>/dev/null; do
  grep -q "VALIDATE_FAILED" $R/gen.log 2>/dev/null && { echo "=== validation failed, stopping"; exit 1; }
  sleep 300
done
mkdir -p features_v6
[ -f features_v6/meta/test_family_meta.npz ] || $PY -m robojepa.v6.features --meta_only --out features_v6/meta > $R/meta.log 2>&1 || exit 1

run() {  # name module args...   (needs $F and $O set)
  if grep -q "^test_family / all" $O/$1.log 2>/dev/null; then echo "=== $E/$1 already done"; return; fi
  echo "=== $E/$1 start $(date +%T)"
  $PY -m "${@:2}" --features $F --out $O/$1 >> $O/$1.log 2>&1
  echo "=== $E/$1 exit $? $(date +%T)"; grep -E "^[a-z_]+ / all " $O/$1.log
}
f=0.25  # data efficiency: labels from 25% of training scenes; the predictor keeps all (unlabeled) scenes
de_runs() {  # needs $E $F $O
  run de${f}_oracle robojepa.v4.oracle $T5 --scene_frac $f
  run de${f}_ft robojepa.v4.pilot --model scorer_ft --two_frame --scorer $O/de${f}_oracle/scorer.pt --predictor $O/pred/model.pt --scene_frac $f --steps 5000 --eval_every 500
  run de${f}_direct robojepa.v4.pilot --model direct --scorer $O/oracle2/scorer.pt --two_frame --scene_frac $f
  run de${f}_direct_reg robojepa.v4.pilot --model direct --scorer $O/oracle2/scorer.pt --two_frame --scene_frac $f --dropout 0.1 --token_drop 0.25 --wd 0.1
}
T5="--text tokens --text_model google-t5/t5-base --layers 4 --two_frame"
for E in $ENCODERS; do
  F=features_v6/$E; O=$R/$E; mkdir -p $O
  if ! grep -q FEATURES_DONE $O/features.log 2>/dev/null; then
    echo "=== $E features start $(date +%T)"
    $PY -m robojepa.v6.features --encoder $E --out $F >> $O/features.log 2>&1 || { echo "=== $E features FAILED"; continue; }
  fi
  run oracle2 robojepa.v4.oracle $T5
  run pred robojepa.v4.pilot --model predictor --two_frame --scorer $O/oracle2/scorer.pt
  run ft2 robojepa.v4.pilot --model scorer_ft --two_frame --scorer $O/oracle2/scorer.pt --predictor $O/pred/model.pt --steps 5000 --eval_every 500
  run direct robojepa.v4.pilot --model direct --scorer $O/oracle2/scorer.pt --two_frame
  run direct_reg robojepa.v4.pilot --model direct --scorer $O/oracle2/scorer.pt --two_frame --dropout 0.1 --token_drop 0.25 --wd 0.1
done
for E in $ENCODERS; do
  F=features_v6/$E; O=$R/$E
  de_runs
done
echo "=== all done $(date +%T)"
