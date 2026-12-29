"""Export four original Motion20 records. Run with the external Motion20 rendering environment."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CASES = {
    "base": ("D2", "train-W-08-09-11"),
    "turn": ("D2", "train-W-08-09-12"),
    "scene": ("quick", "T3-H-train-W-08-09-11-0"),
    "floor": ("mat", "material-train-W-08-09-11"),
}


def get_row(path, uid):
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["uid"] == uid:
                return row
    raise KeyError(uid)


def export():
    import venues
    from design import play
    from draw20 import Stage, rgb

    src = Path(os.environ["M"]) / "01_数据"
    original = Stage(0)

    # Same four ground meshes as Motion20's controls stage. One material per group.
    class Ground(Stage):
        def bind(self, r, v):
            self.fixed = None
            self.material = r["material_id"]
            super().bind(r, v)

        def place(self, name, *a, **kw):
            if name in {"interior0", "interior1", "environment_L", "environment_M"}:
                name += f"_var{self.material}"
            return super().place(name, *a, **kw)

    out = {}
    for key, (manifest, uid) in CASES.items():
        row = get_row(src / (manifest + ".jsonl"), uid)
        assert play(row, row["acts"], uid) == row
        if manifest == "mat":
            venues.modeldir = Path(os.environ["DXW"]) / "ground-compiled"
            stage = Ground(0)
        else:
            stage = original
        raw = stage.record(row)
        x = rgb(raw)
        ids = np.ascontiguousarray(raw[..., 3])
        assert raw.shape == (9, 640, 640, 4) and raw.dtype == np.uint8
        frames = [Image.fromarray(f) for f in x]
        frames[0].save(
            HERE / (key + ".webp"),
            save_all=True,
            append_images=frames[1:],
            lossless=True,
            method=4,
            duration=250,
            loop=0,
        )
        Image.fromarray(ids.reshape(9 * 640, 640)).save(HERE / (key + "-ids.png"))
        out[key] = {
            "manifest": manifest,
            "row": row,
            "rgb_sha256": hashlib.sha256(x).hexdigest(),
            "ids_sha256": hashlib.sha256(ids).hexdigest(),
        }
        print(key, uid, hashlib.sha256(x[0]).hexdigest(), np.unique(ids))
    (HERE / "cases.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    export()
