export WORLD3D=1
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export LD_LIBRARY_PATH="$TMP2/thirdparty/mesa/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
export SIMPY="${UMM_SIM_PYTHON:-$PY}"
export PYTHONPATH=$X/three:$X:$X/generation:$PYTHONPATH
mkdir -p "$S/data" "$S/logs" "$GWORK" "$T/frames" "$T/gen" "$T/images"
