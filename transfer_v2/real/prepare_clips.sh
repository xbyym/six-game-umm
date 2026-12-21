#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in
  inputs)
    test -e "$T/frames/new.ready" && test -e "$T/frames/blind.ready"
    python3 -u tests/strict_domain.py --logic
    python3 -u tests/audit.py
    python3 -u tests/transition_audit.py
    python3 -u materialize.py
    python3 -u three/templates3d.py
    ;;
  before)
    python3 -u real/quality.py
    python3 -u tests/strict_domain.py --frames
    ;;
  videos)
    python3 -u three/focus3d.py
    bash three/prepare_clips.sh
    python3 -u tests/reference3d.py
    python3 -u tests/key_support.py
    python3 -u tests/three_sampler.py
    python3 -u real/cross_domain.py
    ;;
  shift)
    [[ ${RELIGHT_STAGE:-0} == 1 ]]
    python3 -u real/shift_inputs.py
    python3 -u real/quality.py
    python3 -u tests/strict_domain.py --frames
    python3 -u generation/dataset.py no-anchors
    cp "$GWORK"/{manifest.jsonl,blocks.jsonl,templates.npz} "$S/data"
    python3 -u generation/references.py
    python3 -u tests/test_measures.py
    python3 -u tests/key_support.py
    python3 -u real/cross_domain.py
    ;;
  *) exit 2;;
esac
