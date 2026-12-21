#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
mode=$1
tag=${2:-vae}
export JOINT=0 VIEW=ev
export TRITON_CACHE_DIR="$TMP2/triton"
export SOURCE=umm BRANCH=u NATIVE_KV=0
case "$tag" in
 G0|F0|vae|3pure|tiny0) export PARENT=pure5k SOURCE=pure BRANCH=none ;;
 F1|G1|S1|O1|FS1|3ev|tiny1|3e|tinyE) export PARENT=native_ev NATIVE_KV=1 ;;
 F2|G2|S2|O2|FS2|3pev|3pe|tinyP|tinyPE) export PARENT=ev ;;
 F3|G3|S3|O3|FS3|3qev|3qe|tinyQ|tinyQE) export PARENT=g6 SOURCE=q27 BRANCH=q ;;
 *) echo "unknown experiment $tag";exit 2 ;;
esac
case "$tag" in
 O1|O2) export BRANCH=u0 ;;
 O3) export BRANCH=q0 ;;
 S1|S2|FS1|FS2) export BRANCH=us ;;
 S3|FS3) export BRANCH=qs ;;
esac
export WAN_FULL=${WAN_FULL:-1}
if test "$SOURCE" == q27;then
 source qenv.sh
 export VAE_DEC_TILE=${VAE_DEC_TILE:-2} VAE_ENC_TILE=${VAE_ENC_TILE:-3} EVAL_BATCH=${EVAL_BATCH:-8}
else
 export VAE_DEC_TILE=${VAE_DEC_TILE:-3} VAE_ENC_TILE=${VAE_ENC_TILE:-6} EVAL_BATCH=${EVAL_BATCH:-12}
fi
if [[ $tag == tiny* ]];then export TINY=1 GEN_UPDATES=${GEN_UPDATES:-500};fi
if [[ ${WORLD3D:-0} == 1 && $SOURCE == umm ]];then export BRANCH=${THREE_BRANCH:-u};fi
export GCACHE="$S/$tag"
case "$tag" in
 3e|3pev|3pe|3qev|3qe|tinyE|tinyQ|tinyQE|tinyP|tinyPE)
    [[ ${WORLD3D:-0} == 1 ]]
    export GCACHE="$S/extra/$tag"
    if [[ $SOURCE == q27 ]];then export BRANCH=qs;fi
    case "$tag" in 3e|3pe|3qe|tinyE|tinyQE|tinyPE) export VIEW=e;; esac ;;
esac
if [[ -n ${OPEN_TEST:-} ]];then
  [[ $mode == eval && $REAL_STAGE == 1 && $tag == 3* ]]
  case "$OPEN_TEST" in
    original|calibrated|relit) export FROZEN_SOURCE_3D=1 ;;
    interpreter) export FROZEN_SOURCE_3D=0 ;;
    *) exit 2 ;;
  esac
  export GCACHE="$S/transfer/${OPEN_TEST}-$tag"
fi
if [[ ${INVENTORY_PROBE:-0} == 1 ]];then
  [[ $mode == eval && $WORLD3D == 1 && -z ${OPEN_TEST:-} ]]
  if [[ ${RAMP_GRID:-0} == 1 ]]; then
    [[ $PHASES == position && -s "$S/positions/ready.json" && -s "$S/boards/board-$tag/eval-complete.json" ]]
    export GWORK="$T/positions" GCACHE="$S/positions/position-$tag"
    cmp "$GWORK/manifest.jsonl" "$S/positions/manifest.jsonl"
    cmp "$GWORK/templates.npz" "$S/data/templates.npz"
  else
    [[ $PHASES == inventory ]]
    export GWORK="$T/controlled/work" GCACHE="$S/boards/board-$tag"
    [[ -s "$GWORK/manifest.jsonl" && -s "$S/boards/ground-truth.json" ]]
  fi
fi
mkdir -p "$GCACHE" "$S/logs" "$T/gen"
exec 9>"$TMP2/under.lock";flock -n 9
run_six(){ "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=6 "$@"; }
case "$mode" in
 z) run_six generation/latents.py new
    "$PY" -u generation/latents.py check
    "$PY" -u generation/effects.py ;;
 observe) run_six generation/reobserve.py ;;
 cache) run_six generation/featurebuild.py ;;
 train) export REVIEW_EACH=${REVIEW_EACH:-0};run_six generation/fit.py train ;;
 eval) if [[ $tag == vae ]];then export CEILING=1;fi
    run_six generation/fit.py eval ;;
 swap) GEN_PARENT=$(python3 reporting/local10k.py locate "$tag")
    export GEN_PARENT MODES="noe,nov,swape,swapv" PHASES="ablate"
    run_six generation/fit.py eval ;;
 *) echo "unknown stage $mode";exit 2 ;;
esac
