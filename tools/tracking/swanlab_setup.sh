#!/usr/bin/env bash
# Configure SwanLab once for the user account running the training jobs.
set -euo pipefail
umask 077
base="$HOME/.local/share/umm-swanlab"
mkdir -p "$base"
cd "$base"
if [[ ! -x venv/bin/swanlab ]]; then
    python3 -m venv --without-pip venv
    python3 -m pip --python venv/bin/python install --index-url https://pypi.org/simple swanlab==0.10.7
fi
case "${1:-login}" in
    login)
        venv/bin/swanlab login --relogin
        venv/bin/swanlab verify
        ;;
    verify) venv/bin/swanlab verify ;;
    install) venv/bin/python -I -c 'import swanlab; print(swanlab.__version__)' ;;
    sync)
        args=(--project "${UMM_SWANLAB_PROJECT:-umm}")
        if [[ -n "${UMM_SWANLAB_WORKSPACE:-}" ]]; then
            args+=(--workspace "$UMM_SWANLAB_WORKSPACE")
        fi
        venv/bin/swanlab sync "${args[@]}" "${2:?Pass an absolute SwanLab run directory}"
        ;;
    *) echo 'Use login, verify, install or sync' >&2; exit 2 ;;
esac
