#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
if [[ $1 == select || $1 == gate ]];then exec python3 three/choose_model.py "$1"; fi
if [[ $1 == z ]];then exec bash gen.sh z; fi
if [[ $1 == ceiling ]];then export PHASES=val,testA,testB,testC,keys;exec bash gen.sh eval vae;fi
read -r THREE_BRANCH ev pure < <(python3 -c 'import os,json
d=json.load(open(os.environ["S"]+"/selection.json"));print(d["branch"],d["parent_ev"],d["parent_pure"])')
export THREE_BRANCH GEN_ORIGIN=0
case "$1" in
 under) exec bash under.sh "$THREE_BRANCH";;
 cache) exec bash gen.sh cache 3ev;;
 tiny0|3pure) export GEN_PARENT="$pure";;
 tiny1|3ev) export GEN_PARENT="$ev";;
 *) echo "Unknown 3D command" >&2;exit 1;;
esac
exec bash gen.sh train "$1"
