"""Add a playable opposite-berth route to each released ferry opening."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import random

import classic
import game_world as world
from build import block, encode, jd, store


def action_key(actions):
    return tuple((a["move"], a["button"]) for a in actions)


def inputs(commands, mirror):
    keys = []
    for key in commands:
        move = {"left":"right", "right":"left"}.get(key, key) if mirror else key
        keys.append((move if key in world.MOVE else "stay", key if key == "interact" else "none"))
    return tuple(keys)


def choose_controls(spec, assigned):
    layout = spec["layout"]
    prefix = layout["commands"][:layout["primary"] + 1]
    movement = world.route(layout["switch"], (6, 3), True)
    candidates = []
    for waiting in range(12 - len(prefix) - len(movement)):
        # At most one vertical move and a few wait actions. Avoid factorial enumeration.
        tail_length = len(movement) + waiting
        for up in range(tail_length):
            slots = [i for i in range(tail_length) if i != up]
            for rests in itertools.combinations(slots, waiting):
                moves = ["up" if i == up else "wait" if i in rests else "right" for i in range(tail_length)]
                commands = prefix + moves + ["interact"]
                commands += ["wait"] * (12 - len(commands))
                signature = inputs(commands, layout["mirror"])
                if assigned.get(signature, spec["split"]) == spec["split"]:
                    candidates.append((commands, signature))
    if not candidates:
        raise ValueError((spec["group"], "cannot isolate this action schedule across splits"))
    random.Random(layout["variant"]).shuffle(candidates)
    commands, signature = candidates[0]
    assigned[signature] = spec["split"]
    return commands


def check_base(records, specs):
    corrected = []
    changes = []
    for row in records:
        layout = specs[row["group"]]["layout"]
        commands = list(layout["commands"])
        if row["case"] == "omit": commands[layout["primary"]] = "wait"
        if row["case"] == "short": commands[layout["secondary"]] = "wait"
        plan = world.shot("ferry", layout["variant"], "v2", spec=layout, commands=commands, rule_mode=row["mode"])
        projected = [plan["frames"][f] for f in row["source_indices"]]
        states = [[fr[k] for k in ("active","arrived","powered","won")] for fr in projected]
        assert [classic.norm(fr["p"]) for fr in projected] == row["observed_xy"]
        assert all([v[i] for i in (0,1,3)] == [w[i] for i in (0,1,3)] for v,w in zip(states, row["states"]))
        assert [e["kind"] for e in plan["events"]] == [e["name"] for e in row["pulses"]]
        pulses = []
        for e, old in zip(plan["events"], row["pulses"]):
            frame = next(i for i,original in enumerate(row["source_indices"]) if original >= e["frame"])
            pulses.append(dict(old, frame=frame, source_frame=e["frame"]))
            if e["kind"] != "ferry_docked_at_player_berth":
                assert pulses[-1] == old
        labels = [[0]*6 for _ in range(12)]
        for pulse in pulses: labels[(pulse["frame"]-1)//4][pulse["column"]] = 1
        if states != row["states"] or pulses != row["pulses"]:
            old = next(e for e in row["pulses"] if e["column"] == 3)
            new = next(e for e in pulses if e["column"] == 3)
            assert new["frame"] >= old["frame"]
            changes.append(dict(id=row["id"], old_ready_frame=old["frame"], new_ready_frame=new["frame"],
                                old_source_frame=old["source_frame"], new_source_frame=new["source_frame"],
                                video_sha256=row["video_sha256"]))
            corrected.append(dict(row, states=states, pulses=pulses, events=labels))
    return corrected,changes


def build_pair(args):
    dest, base, spec, commands = args
    layout = dict(spec["layout"], commands=commands, goal=(6,3), secondary=len(commands)-1)
    group = spec["group"]
    group_dir = dest/"groups"/group
    group_dir.mkdir(parents=True, exist_ok=True)
    store(group_dir/"spec.json", {**spec, "layout":layout})
    pair = []
    for mode in (0, 1):
        images, row = classic.episode("ferry", layout, "opposite_berth", mode)
        folder = group_dir/f"opposite_berth-r{mode}"
        folder.mkdir(exist_ok=True)
        verified = encode(images, folder)
        labels = [[0]*6 for _ in range(12)]
        for pulse in row["pulses"]:
            labels[(pulse["frame"]-1)//4][pulse["column"]] = 1
        rel = folder.relative_to(dest).as_posix()
        row.update(id=f"{group}-opposite_berth-r{mode}", group=group, game="ferry", case="opposite_berth",
                   mode=mode, split=spec["split"], video=rel+"/video.mp4", first=rel+"/first.png",
                   geometry_hash=spec["geometry_hash"], route_family=spec["route_family"],
                   events=labels, origin="opposite_berth_supplement", **verified)
        if row["states"][-1][-1] != bool(mode):
            raise ValueError((row["id"], row["pulses"]))
        store(folder/"episode.json", row)
        pair.append(row)
    original = json.loads((base/"groups"/group/"full-r0"/"episode.json").read_text(encoding="utf8"))
    assert pair[0]["first_rgb_sha256"] == pair[1]["first_rgb_sha256"] == original["first_rgb_sha256"]
    assert pair[0]["actions"] == pair[1]["actions"] and pair[0]["xy"] == pair[1]["xy"]
    assert pair[0]["actions"] != original["actions"]
    return pair


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--plan-only",action="store_true")
    args=parser.parse_args()
    specs={r["group"]:r for r in json.loads((args.dataset/"layout-plan.json").read_text(encoding="utf8")) if r["game"]=="ferry"}
    records=[r for r in (json.loads(l) for l in (args.dataset/"episodes.jsonl").read_text(encoding="utf8").splitlines()) if r["game"]=="ferry"]
    assert len(records)==384 and len(specs)==64
    corrected,changes=check_base(records,specs)
    owners = {}
    for row in records:
        # Some existing abbreviated controls coincide across splits. No new control may
        # reproduce a schedule from a different split, even in that case.
        signature = action_key(row["actions"])
        previous = owners.get(signature,row["split"])
        owners[signature] = row["split"] if previous == row["split"] else "multiple"
    jobs = [(args.output,args.dataset,s,choose_controls(s,owners)) for s in specs.values()]
    for _,_,s,commands in jobs:
        for mode in (0,1):
            plan=world.shot("ferry",s["layout"]["variant"],"v2",spec=s["layout"],commands=commands,rule_mode=mode)
            assert plan["frames"][-1]["won"]==bool(mode), (s["group"],commands,mode)
    print("Verified 384 ferry episodes and 128 new plans; dock timing corrections:",len(changes),flush=True)
    if args.plan_only:return
    args.output.mkdir(parents=True,exist_ok=True)
    for row in corrected:
        store(args.output/"corrected"/row["group"]/(row["case"]+f'-r{row["mode"]}')/"episode.json",row)
    store(args.output/"timing-corrections.json",changes)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for pair in pool.map(build_pair,jobs) for r in pair]
    allblocks=[block(r,r["states"],r["events"],k) for r in rows for k in range(0,12,2)]
    for name,values in (("episodes",rows),("blocks",allblocks)):
        (args.output/(name+".jsonl")).write_text("".join(jd(r)+"\n" for r in values),encoding="utf8")
    all_ferry=records+rows
    for split in ("train","val","test"):
        p=[r for r in all_ferry if r["split"]==split]
        assert sum(r["states"][-1][-1] for r in p if r["mode"]==0)==sum(r["states"][-1][-1] for r in p if r["mode"]==1)
    for r in rows:
        assert hashlib.sha256((args.output/r["video"]).read_bytes()).hexdigest()==r["video_sha256"]
    audit=dict(videos=len(rows),groups=len(specs),blocks=len(allblocks),frames=sum(r["frames"] for r in rows),
               split=Counter(r["split"] for r in rows),base_ferry_records_recomputed=len(records),
               old_dock_timing_revised_at_source=len(changes),
               old_dock_timing_revised_in_49_frames=sum(r["old_ready_frame"]!=r["new_ready_frame"] for r in changes),
               both_rules_wins=[sum(r["states"][-1][-1] for r in all_ferry if r["mode"]==m) for m in (0,1)],
               minimum_frame_psnr_db=min(r["minimum_frame_psnr_db"] for r in rows),
               new_schedules_do_not_cross_splits=True,
               same_first_as_published_base=True)
    store(args.output/"audit.json",audit)
    print(jd(audit),flush=True)


if __name__=="__main__": main()
