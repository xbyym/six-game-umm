export REAL_STAGE=1 WORLD3D=1
source "$(dirname "${BASH_SOURCE[0]}")/../three/env.sh"
export PYTHONPATH=$X/real:$PYTHONPATH
export TRANSFER_FROM="$SAVE2/three" UMAXSTEPS=500 QMAXSTEPS=500
mkdir -p "$S/extra" "$S/transfer" "$DL"
