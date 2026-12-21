#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
for tag in train testA testB testC keys val;do test -f "$T/frames/$tag.ready";done
test -f "$GWORK/roi.npy"
python3 -u tests/audit.py images
"$PY" -u tests/text_audit.py
python3 -u generation/dataset.py
cp "$GWORK"/{manifest.jsonl,blocks.jsonl,templates.npz,anchors.json} "$S/data"
python3 -u generation/featspec.py
"$PY" -u generation/latents.py plan
"$PY" -u generation/datafeed.py
"$PY" -u tests/protocol.py
python3 -u generation/references.py
python3 -u tests/test_measures.py
python3 -u tests/crossmodal.py
date -u
