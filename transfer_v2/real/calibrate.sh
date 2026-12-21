#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
if [[ ${1:-} != prepared ]];then python3 -u real/fit_locator.py;fi
python3 -u real/commit_locator.py
python3 -u generation/dataset.py anchors
"$PY" -u generation/datafeed.py
"$PY" -u tests/protocol.py
python3 -u real/commit_locator.py verify
