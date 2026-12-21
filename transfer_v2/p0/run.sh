#!/bin/bash
# P0 alone acquires the six-GPU training lock for each invocation.
set -eo pipefail
d="$1";mode="$2";tag="${3:-}"
if [[ "$d" == challenge ]];then export CHALLENGE=1;d=real;else unset CHALLENGE;fi
if [[ "$mode" == eval && "$tag" != implicit && "$tag" != pred ]]; then
  echo "Unsupported evaluation tag" >&2
  exit 2
fi
source "$(dirname "$0")/env.sh" "$d"
exec 9>"$TMP2/under.lock"
flock -n 9
test -s "$PRESULT/data/checks.json"
export PARENT=native_ev MODES=base P0_TAG="$tag" GC_BLOCKS=0
run_six(){ "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=6 "$@"; }
case "$mode" in
 predict)
   [[ "${CHALLENGE:-0}" == 0 ]]
   if [[ ! -s "$PRESULT/data/predicted.json" ]];then run_six p0/predict.py;fi
   echo "Finished IDs $d";exit;;
 train)
   [[ "${CHALLENGE:-0}" == 0 && "$tag" =~ ^(pred|oracle)$ ]]
   key=initial
   export GCACHE="$PRESULT/runs/p0-$tag"
   if [[ -s "$GCACHE/finished.json" ]];then echo "Training exists $d $tag";exit;fi
   test -s "$PRESULT/data/$tag.i16";;
 eval)
   case "$tag" in
    implicit) key=implicit;;
    pred) key=pred;;
    *)exit 2;;
   esac
   if [[ "${CHALLENGE:-0}" == 1 ]];then export PHASES=challenge
   else
    [[ "$tag" == implicit ]]
    export PHASES=testA,testB,testC,keys
   fi
   export GCACHE="$PRESULT/runs/p0-$tag"
   if [[ -s "$GCACHE/eval-complete.json" ]];then echo "Inference exists $1 $tag";exit;fi;;
 *)exit 2;;
esac
mkdir -p "$GCACHE"
python3 -u p0/stage.py "$key"
export GEN_PARENT="$T/weights/$key.pt"
echo "Starting P0 $1 $mode $tag"
run_six p0/runner.py "$mode"
echo "Finished P0 $1 $mode $tag"
