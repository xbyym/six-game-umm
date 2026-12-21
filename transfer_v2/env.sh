# Source inside a fresh subshell for each domain. Keep input and output paths absolute.
export X="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export P="$(dirname "$X")"
export S="${UMM_STORE:?Set UMM_STORE to an absolute transfer_v2 artifact directory}"
export T="${UMM_SCRATCH:?Set UMM_SCRATCH to an absolute local work directory}"
[[ "$S" = /* && "$T" = /* && "$S" != "$T" ]] || return 2
export ROOT2="$X" SAVE2="$S" TMP2="$T" DL="${UMM_EXPORT:-$T/export}"
export PY="${UMM_PYTHON:-$(command -v python3)}" D="${UMM_LEGACY_DATA:-$P/datasets/four_games_v11}"
export OLD="${UMM_LEGACY_CODE:-$P/quad_mix7}" OT="${UMM_LEGACY_CACHE:-$T/legacy}" OS="${UMM_LEGACY_STORE:-$S/legacy}"
export UMM_MODELS="${UMM_MODELS:-$P/models/lance}"
export PYTHONPATH="$P/Lance:$P/umm:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$S" "$T" "$DL"
if [[ ${WORLD3D:-0} == 1 ]]; then export S="$SAVE2/three" T="$TMP2/three"; fi
if [[ ${REAL_STAGE:-0} == 1 ]]; then
  [[ ${WORLD3D:-0} == 1 ]] || return 2
  export S="$SAVE2/real" T="$TMP2/real" DL="$DL/real"
  if [[ ${RELIGHT_STAGE:-0} == 1 ]]; then
    export S="$S/relight" T="$T/relight" DL="$DL/relight"
  fi
fi
export CACHE_DIR=$T R=$S GWORK=$T/work GCACHE=$T/gen
export PYTHONPATH=$X:$X/generation:$PYTHONPATH RAYON_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
cd "$X"
if [[ -z ${UMM_PYTHON:-} && -e "$TMP2/runtime.ready" ]];then export PY="$TMP2/runtime/bin/python";fi

export GEN_BLOCKS=${GEN_BLOCKS:-192}
