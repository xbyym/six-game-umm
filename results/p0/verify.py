"""Audit exported records with Python 3.10+, no GPU or downloaded weights."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "transfer_v2"
DOMAINS = ("three", "real")
TAGS = ("implicit", "pred")


def rows(file):
    with (HERE / file).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain enabled")
    sources = json.loads((SRC / "code-sha256.json").read_bytes())
    for name, expected in sources.items():
        assert hashlib.sha256((SRC / name).read_bytes()).hexdigest() == expected, name
    print(len(sources), "source files OK")

    cfg = json.loads((HERE / "checkpoints.json").read_bytes())
    fast = {(r["domain"], r["tag"], int(r["step"])): r
            for r in rows("learning.csv") if r["phase"] == "fast"}
    val = {(r["domain"], r["tag"]): r for r in rows("learning.csv")
           if r["phase"] == "val" and r["step"] == "5000"}
    for d in DOMAINS:
        for t in TAGS:
            key = d + "-" + t
            run = cfg[key]
            c = run["config"]
            assert c["steps"] == run["finished"]["step"] == 5000
            assert c["full"] == 20000 and c["blocks"] == 40000
            assert c["world"] * c["micro"] * c["accum"] == c["global_batch"] == 192
            assert c["index_sha256"] == cfg[d + "-implicit"]["config"]["index_sha256"]
            assert run["parent"] == cfg[d + "-implicit"]["parent"]
            if t != "implicit":
                assert c["init_sha256"] == run["parent"]["sha256"]
            lines = (HERE / "logs" / (key + ".jsonl")).read_text().splitlines()
            log = [json.loads(line) for line in lines]
            assert [r["step"] for r in log] == list(range(1, 6)) + list(range(10, 5001, 10))
            for r in log:
                assert math.isfinite(r["grad"]) and math.isfinite(r["loss"])
                assert math.isclose(r["loss"], r["video"] + .35*r["local"], rel_tol=2e-6)
            for step in range(500, 5001, 500):
                window = [r for r in log if step-500 < r["step"] <= step and r["step"] % 10 == 0]
                assert len(window) == 50
                mean = statistics.fmean(r["loss"] for r in window)
                assert math.isclose(mean, float(fast[d, t, step]["mean_loss"]), rel_tol=1e-8)
            assert val[d, t]["n"] == "144"
            print(key, f"last-window loss {mean:.6f}", "val", val[d, t]["hit"] + "/144")

    results = {(d, s, t): {} for d in DOMAINS for s in "ABC" for t in TAGS}
    for r in rows("pair-margins.csv"):
        dst = results[r["domain"], r["split"], r["tag"]]
        assert r["pair"] not in dst
        a, b, e = map(float, (r["margin_a"], r["margin_b"], r["err"]))
        assert all(map(math.isfinite, (a, b, e)))
        passed = min(a, b) >= .25 and e <= .45
        assert int(passed) == int(r["strong"])
        dst[r["pair"]] = passed
    summary = {(r["domain"], r["tag"]): r for r in rows("p0-summary.csv")}
    for (d, s, t), by_id in results.items():
        assert len(by_id) == 1000 and by_id.keys() == results[d, s, "implicit"].keys()
        assert sum(by_id.values()) == int(summary[d, t][s]), (d, s, t)
    for d in DOMAINS:
        for t in TAGS:
            print(d, t, "A/B/C", *(sum(results[d, s, t].values()) for s in "ABC"))


if __name__ == "__main__":
    main()
