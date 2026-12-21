#!/bin/bash
# Explicit single-job launch for the additional E and 27B runs.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export GEN_ORIGIN=0 THREE_BRANCH=us
case "${1:-}" in
  under-q) export QBATCH=8 QEVAL=12 QMAXSTEPS=500;exec bash under.sh qs ;;
  cache-q) python3 stage_weights.py qs;exec bash gen.sh cache 3qev ;;
  tinyE|3e) parent=S1 ;;
  3pev|3pe|tinyP|tinyPE) parent=S2 ;;
  3qev|3qe|tinyQ|tinyQE) parent=S3 ;;
  *) echo "Unrecognized additional 3D run" >&2;exit 2;;
esac
export GEN_PARENT="$SAVE2/$parent/step-010000.pt"
if [[ "${REAL_STAGE:-0}" == 1 ]];then
  case "$1" in
    tinyE) from=3e;; tinyP) from=3pev;; tinyPE) from=3pe;; tinyQ) from=3qev;; tinyQE) from=3qe;;
    *) from="$1";;
  esac
  export GEN_PARENT="$SAVE2/three/extra/$from/step-005000.pt"
fi
[[ -s "$GEN_PARENT" ]]
[[ ! -f "$S/extra/$1/finished.json" ]] || { echo 'Already completed';exit 0; }
exec bash gen.sh train "$1"
