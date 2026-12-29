"""Project SwanLab logging. The training process only needs the standard library."""
import atexit
import json
import math
import numbers
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

HOME = Path.home() / ".local/share/umm-swanlab"
_job = None


def _primary():
    dist = getattr(sys.modules.get("torch"), "distributed", None)
    if dist and dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return os.getenv("RANK", os.getenv("SLURM_PROCID", "0")) == "0"


def _numbers(prefix, obj, out):
    if isinstance(obj, dict):
        for key, item in obj.items():
            _numbers(f"{prefix}/{key}", item, out)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _numbers(f"{prefix}/{i}", item, out)
    elif isinstance(obj, numbers.Real) and math.isfinite(obj):
        out[prefix] = float(obj)


def _write(record):
    print(json.dumps(record, allow_nan=False), file=_job[1], flush=True)


def finish():
    global _job
    if _job is None or _job[0] != os.getpid():
        return
    _, stream, worker = _job
    try:
        _write({"end": True})
        stream.close()
        worker.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        print("[SwanLab] Check local log:", stream.name, file=sys.stderr)
    finally:
        _job = None


atexit.register(finish)


def start(name, config=None):
    """Call once per experiment. Pass only explicitly selected public hyperparameters."""
    global _job
    if not _primary() or os.getenv("SWANLAB_MODE") == "disabled":
        return
    finish()
    try:
        queue = HOME / "queue"
        queue.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = queue / (time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10] + ".jsonl")
        cfg = {"world_size": int(os.getenv("WORLD_SIZE", "1")), **(config or {})}
        header = dict(name=name, config=cfg, workspace=os.getenv("UMM_SWANLAB_WORKSPACE") or None,
                      project=os.getenv("UMM_SWANLAB_PROJECT") or "umm", public=False)
        stream = path.open("x")
        print(json.dumps(header, allow_nan=False), file=stream, flush=True)
        python = HOME / "venv/bin/python"
        worker = subprocess.Popen([str(python) if python.exists() else sys.executable,
                                   "-I", "-u", str(Path(__file__).resolve()), str(path), str(os.getpid())],
                                  stdin=subprocess.DEVNULL, cwd=HOME)
        _job = (os.getpid(), stream, worker)
    except Exception as exc:
        print("[SwanLab] Cannot start logger:", type(exc).__name__, file=sys.stderr)


def log(step, metrics, group="Eval", *, video=None):
    if _job is None or _job[0] != os.getpid():
        return
    try:
        data = {}
        _numbers(group, metrics, data)
        record = {"step": int(step), "data": data}
        if video is not None and Path(video).is_file():
            record["video"] = str(Path(video).resolve())
        if data or "video" in record:
            _write(record)
    except Exception as exc:
        print("[SwanLab] Skipped record:", type(exc).__name__, file=sys.stderr)


def train(step, loss, opt, grad=None, *, reduced=False, **extra):
    """Record only the scalar loss used by this loop. Never run extra collectives."""
    if _job is None or _job[0] != os.getpid():
        return
    try:
        label = "loss" if reduced or os.getenv("WORLD_SIZE", "1") == "1" else "loss_rank0"
        metrics = {label: float(loss.detach() if hasattr(loss, "detach") else loss),
                   "lr": float(opt.param_groups[0]["lr"]), **extra}
        if grad is not None:
            metrics["grad_norm"] = float(grad)
        torch = sys.modules.get("torch")
        if torch and torch.cuda.is_initialized():
            metrics["peak_allocated_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        log(step, metrics, "Train")
    except Exception as exc:
        print("[SwanLab] Skipped training record:", type(exc).__name__, file=sys.stderr)


def _consume(path, parent):
    import swanlab
    settings = swanlab.Settings(interactive=False, terminal={"proxy_type": "none"},
                                probe={"git": False, "requirements": False, "runtime": False,
                                       "hardware": False, "monitor": False})
    online = bool(settings.api_key) and os.getenv("SWANLAB_MODE", "online") == "online"
    if not online:
        print("[SwanLab] Offline. For cloud logging run ~/.local/share/umm-swanlab/venv/bin/swanlab login")
    with path.open() as stream:
        header = json.loads(stream.readline())
        run = swanlab.init(**header, settings=settings, log_dir=str(HOME / "logs"),
                           mode="online" if online else "offline", on_online_error="offline")
        print("[SwanLab]", run.mode, header["name"], "journal", path)
        try:
            while True:
                pos = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    if os.getppid() != parent:
                        break
                    stream.seek(pos)
                    time.sleep(0.25)
                    continue
                record = json.loads(line)
                if "end" in record:
                    break
                data = record["data"]
                if "video" in record:
                    try:
                        data["Review/video"] = swanlab.Video(record["video"])
                    except Exception as exc:
                        print("[SwanLab] Video skipped:", type(exc).__name__)
                if data:
                    swanlab.log(data, step=record["step"])
        finally:
            swanlab.finish()


if __name__ == "__main__":
    try:
        _consume(Path(sys.argv[1]), int(sys.argv[2]))
    except Exception as exc:
        print("[SwanLab] Logger stopped:", type(exc).__name__, "journal:", sys.argv[1], file=sys.stderr)
        sys.exit(1)
