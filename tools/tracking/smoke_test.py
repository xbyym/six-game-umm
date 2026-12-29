"""Run an offline integration check. No GPU, credentials or training data required."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import umm_swan as swan


def main():
    os.environ.update(SWANLAB_MODE="offline", WORLD_SIZE="32", LOCAL_RANK="0", RANK="16")
    swan.start("skip-secondary-host")
    assert swan._job is None
    os.environ["RANK"] = "0"
    swan.start("offline-smoke", {"steps": 10})
    assert swan._job is not None
    _, stream, worker = swan._job
    try:
        opt = SimpleNamespace(param_groups=[{"lr": 0.0001}])
        swan.train(1, 0.5, opt, 1.0)
        swan.train(10, 0.3, opt, reduced=True)
        swan.log(10, {"iou": 0.7, "label": "ignored"})
    finally:
        swan.finish()
    assert worker.returncode == 0
    header, first, last, evaluation, finish = map(
        json.loads, Path(stream.name).read_text().splitlines()
    )
    assert header["project"] == (os.getenv("UMM_SWANLAB_PROJECT") or "umm")
    assert header["workspace"] == (os.getenv("UMM_SWANLAB_WORKSPACE") or None)
    assert header["config"]["world_size"] == 32
    assert first["data"]["Train/loss_rank0"] == 0.5
    assert last["data"]["Train/loss"] == 0.3
    assert evaluation == {"step": 10, "data": {"Eval/iou": 0.7}}
    assert finish == {"end": True}
    print("Offline tracking check passed.")


if __name__ == "__main__":
    main()
