set -eo pipefail
source "$(dirname "$0")/env.sh"
export BRANCH=$1
mkdir -p "$S/$BRANCH" "$T/$BRANCH"
exec 9>"$TMP2/under.lock"; flock -n 9
if [[ $BRANCH == q* ]];then source qenv.sh; model=qjob.py; export SOURCE=q27 QBATCH=${QBATCH:-8} QEVAL=${QEVAL:-12};else model=start.py;export MICRO=${MICRO:-8};fi
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=6 "$model"
