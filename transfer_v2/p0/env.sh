# P0 is a separate experiment. Existing training and video files are opened read-only.
export PDOMAIN="${1:?three or real}"
unset REAL_STAGE RELIGHT_STAGE INVENTORY_PROBE OPEN_TEST TINY FROZEN_SOURCE_3D SOURCE_TRAJECTORY REVIEW_EACH CEILING
case "$PDOMAIN" in
 three) source "$(dirname "${BASH_SOURCE[0]}")/../three/env.sh";;
 real) source "$(dirname "${BASH_SOURCE[0]}")/../real/env.sh";;
 *) return 2;;
esac
export MAINT="$T" DATASOURCE="$T" PROOT="$SAVE2/p0" PRESULT="$SAVE2/p0/$PDOMAIN" T="$TMP2/p0/$PDOMAIN"
export PDL="${UMM_EXPORT:-$TMP2/export}/p0"
if [[ "${CHALLENGE:-0}" == 1 ]]; then
  [[ "$PDOMAIN" == real ]] || return 2
  export T="$TMP2/p0/challenge" DATASOURCE="$TMP2/handoff" PRESULT="$SAVE2/p0/challenge"
fi
export CACHE_DIR="$T" GWORK="$T/work" GCACHE="$T/gen"
export PYTHONPATH="$X/p0:$PYTHONPATH"
export GEN_BLOCKS=192 GEN_ORIGIN=0 GEN_UPDATES=5000 GEN_MICRO=32 JOINT=0 SOURCE=umm BRANCH=us NATIVE_KV=1 VIEW=e
export WAN_FULL=1 VAE_DEC_TILE=3 VAE_ENC_TILE=6 EVAL_BATCH=12 TRITON_CACHE_DIR="$TMP2/triton"
mkdir -p "$PDL" "$PRESULT"/{data,runs,report,states,rgb-scratch} "$T"/{training,weights} "$PROOT"/{report,logs}
