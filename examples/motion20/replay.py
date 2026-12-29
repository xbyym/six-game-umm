"""Replay the seeded prefix through train-W-08-09 without the GPU renderer."""

import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from transfer_v2.world import flags, move

KEYS = (0, 1, 2, 3, 5)


def step(layout, s, action):
    """Motion20 uses movement only. Levers and the gate act as obstacles."""
    p, mode, c, d, _ = s
    if action == 5:
        return s, "idle"
    walls = {layout["gate"], layout["lever"], layout["leverB"], *layout["walls"]}
    q = move(p, action)
    if q == p:
        return s, "edge"
    if q in walls:
        return s, "wall"
    kind = "walk"
    if q in (c, d):
        target = move(q, action)
        if target == q:
            return s, "push_edge"
        if target in walls or target in (c, d):
            return s, "push_stop"
        if q == c:
            c = target
        else:
            d = target
        kind = "push"
    return [q, flags(layout, c, d, mode), c, d, 0], kind


def layout_for(rng, p, j, seen):
    direction = (p + j) % 4
    mode = (0, 1, 2, 3, 4, 5, 1, 2, 4, 3)[j // 4]
    for _ in range(800):
        q = move(p, direction)
        r = move(q, direction)
        taken = {p}
        crate = wall = None
        if p != q:
            if mode in (1, 2, 3):
                crate = q
                taken.add(q)
            if mode == 3 and q != r:
                wall = r
                taken.add(r)
            if mode in (0, 1, 2, 4):
                taken.update([q, r, move(r, direction)])
            if mode == 4 and q != r:
                crate = r
            if mode == 5:
                wall = q
                taken.add(q)

        def pick(taken=taken):
            cell = rng.choice([i for i in range(35) if i not in taken])
            taken.add(cell)
            return cell

        if crate is None:
            crate = pick()
        if wall is None:
            wall = pick()
        other = pick() if rng.randrange(3) else -1
        top = [i for i in range(7) if i not in taken]
        if not top:
            continue
        gate = rng.choice(top)
        taken.add(gate)
        layout = {
            "gate": gate,
            "lever": pick(),
            "leverB": pick(),
            "pad": pick(),
            "padB": pick(),
            "walls": sorted([wall, pick()]),
        }
        sig = json.dumps(layout, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        m = flags(layout, crate, other, rng.choice([0, 2, 8, 10]))
        return layout, [p, m, crate, other, 0]
    raise RuntimeError("No unused layout found")


def replay():
    rng = random.Random(20261228)
    seen = set()
    # Preserve all random draws (including per-layout shuffles) before this group.
    for index in range(8 * 40 + 10):
        p, j = divmod(index, 40)
        layout, s = layout_for(rng, p, j, seen)
        delta = (j // 4 + 2 * (j % 4) + p) % 5
        routes = [
            (a, b)
            for a, b in itertools.product(KEYS, repeat=2)
            if (KEYS.index(b) - KEYS.index(a)) % 5 != delta
        ]
        rng.shuffle(routes)
    gid = f"train-W-{p:02d}-{j:02d}"

    def branch(actions):
        assert actions in routes
        states = [s]
        kinds = []
        for act in actions:
            state, kind = step(layout, states[-1], act)
            states.append(state)
            kinds.append(kind)
        uid = gid + f"-{actions[0]}{actions[1]}"
        return {
            "venue": "W",
            "l": layout,
            "s": s,
            "gid": gid,
            "uid": uid,
            "acts": list(actions),
            "states": states,
            "kinds": kinds,
        }

    base = branch((1, 1))
    assert routes[0] == (1, 1)
    finishes = [i for i in range(15) for _ in range(280)]
    random.Random(56092).shuffle(finishes)
    floor = dict(
        base, material_id=finishes[index], split="train", uid="material-" + base["uid"]
    )
    digest = hashlib.sha256(base["uid"].encode()).hexdigest()
    venue = "H" if int(digest[:12], 16) % 2 else "G"
    scene = dict(
        base,
        venue=venue,
        shift=[0.0, 0.0],
        test="T3",
        noise=base["uid"],
        uid=f"T3-{venue}-{base['uid']}-0",
    )
    return {"base": base, "turn": branch((1, 2)), "floor": floor, "scene": scene}


def read_case(key):
    with Image.open(HERE / (key + ".webp")) as clip:
        rgb = np.stack(
            [np.asarray(frame.convert("RGB")) for frame in ImageSequence.Iterator(clip)]
        )
    with Image.open(HERE / (key + "-ids.png")) as strip:
        labels = np.asarray(strip).reshape(9, 640, 640)
    return rgb, labels


def verify():
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    rows = replay()
    assert set(rows) == set(cases)
    for key, row in rows.items():
        sample = cases[key]
        assert row == sample["row"], key
        rgb, labels = read_case(key)
        assert rgb.shape == (9, 640, 640, 3) and rgb.dtype == labels.dtype == np.uint8
        assert hashlib.sha256(rgb).hexdigest() == sample["rgb_sha256"]
        assert hashlib.sha256(labels).hexdigest() == sample["ids_sha256"]
        for role in (1, 13, 14):
            assert (labels == role).any(axis=(1, 2)).all()
        if key == "base":
            base_rgb, base_ids = rgb, labels
        elif key == "turn":
            assert np.array_equal(rgb[:5], base_rgb[:5])
            assert np.array_equal(labels[:5], base_ids[:5])
            assert not np.array_equal(labels[-1], base_ids[-1])
        else:
            assert np.array_equal(labels, base_ids)
            assert not np.array_equal(rgb[0], base_rgb[0])
        print(key, row["acts"], row["kinds"], row["states"][-1], "OK")


if __name__ == "__main__":
    verify()
