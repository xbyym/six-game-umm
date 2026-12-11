"""Default to a clone-local workspace. Paths can point to shared read-only inputs."""
import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


def location(variable, default):
    return Path(os.environ.get(variable) or default).expanduser().resolve()


RUNTIME = location("UMM_RUNTIME", PROJECT / "runtime")
MODELS = location("UMM_MODELS", PROJECT / "models" / "lance")
OUTDIR = location("UMM_STANDALONE", RUNTIME / "standalone")
EXTRA = location("UMM_EXTRA", PROJECT / "datasets" / "六游戏事件扩充")
OUTPUTS = location("UMM_OUTPUTS", PROJECT / "outputs")
CACHE = location("UMM_CACHE", OUTPUTS / "latent-cache")
MEDIA = OUTPUTS / "media"
SIMULATOR = PROJECT / "simulator"
SPLITS = PROJECT / "splits"
FONT = os.environ.get("UMM_FONT", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
