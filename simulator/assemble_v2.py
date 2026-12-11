"""Materialize the six-game release with both ferry berths, retaining the earlier release."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile


def rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, contents):
    tmp=path.with_name(path.name+".partial")
    with tmp.open("w", encoding="utf8", newline="\n") as stream:
        stream.write(contents)
    os.replace(tmp,path)


def link(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if not source.samefile(target) and sha(source)!=sha(target):
            raise ValueError(f"Conflicting existing file: {target}")
        return
    try:
        os.link(source,target)
    except OSError:
        shutil.copyfile(source,target)


def blocks_for(row):
    for start in range(0,12,2):
        lo=4*start
        yield dict(id=row["id"]+f"-s{start+1:02}",episode=row["id"],group=row["group"],
                   game=row["game"],split=row["split"],segment=start//4,k=start%4//2,
                   input=dict(video=row["video"],anchor_frame=lo,rule=row["rule"],
                              actions=row["actions"][start:start+2],xy=row["xy"][lo:lo+9]),
                   target=dict(frames=list(range(lo+1,lo+9)),events=row["events"][start:start+2],
                               states=row["states"][lo+1:lo+9],observed_xy=row["observed_xy"][lo+1:lo+9]))


def zip_release(directory, archive):
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            if z.read("dataset-v2/audit.json") != (directory/"audit.json").read_bytes():
                raise ValueError("Existing archive has a different audit")
        return
    tmp=archive.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for p in sorted(directory.rglob("*")):
            if p.is_file():
                z.write(p,arcname="dataset-v2/"+p.relative_to(directory).as_posix())
    with zipfile.ZipFile(tmp) as z:
        error=z.testzip()
        if error is not None: raise IOError(error)
    os.replace(tmp,archive)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--archive",action="store_true")
    args=parser.parse_args()
    base=args.root/"dataset";extra=args.root/"ferry-extra";dest=args.root/"dataset-v2"
    dest.mkdir(parents=True,exist_ok=True)
    metadata=[];pairs=defaultdict(list);openings=defaultdict(set);per_split=Counter()
    for source in (base,extra):
        for row in rows(source/"episodes.jsonl"):
            relative=Path(row["video"]).parent
            target_metadata=source/relative/"episode.json"
            if source==base:
                correction=extra/"corrected"/row["group"]/(row["case"]+f'-r{row["mode"]}')/"episode.json"
                if correction.is_file():
                    target_metadata=correction
                    row=json.loads(correction.read_text(encoding="utf8"))
            for key in ("video","first"):
                link(source/row[key],dest/row[key])
            link(target_metadata,dest/relative/"episode.json")
            assert sha(dest/row["video"])==row["video_sha256"]
            metadata.append(row);per_split[row["split"]]+=1
            pairs[row["group"],row["case"]].append(row)
            openings[row["group"]].add(row["first_rgb_sha256"])
    for group in openings:
        link(base/"groups"/group/"spec.json",dest/"groups"/group/"spec.json")
        variant=extra/"groups"/group/"spec.json"
        if variant.exists():link(variant,dest/"groups"/group/"opposite-berth-spec.json")
    for file in ("event-vocabulary.json","layout-plan.json"):
        link(base/file,dest/file)
    link(extra/"timing-corrections.json",dest/"ferry-timing-corrections.json")
    link(extra/"audit.json",dest/"ferry-supplement-audit.json")
    assert len(metadata)==2432 and len({r["id"] for r in metadata})==2432
    assert len(openings)==384 and all(len(o)==1 for o in openings.values())
    assert per_split=={"train":1824,"val":304,"test":304}
    goal_changes=0;event_changes=0
    for a,b in pairs.values():
        assert (a["mode"]!=b["mode"] and a["rule"]!=b["rule"] and
                all(a[k]==b[k] for k in ("actions","xy","first_rgb_sha256","split")))
        goal_changes+=a["states"][-1][-1]!=b["states"][-1][-1]
        event_changes+=a["events"]!=b["events"]
    compact=lambda r: json.dumps(r,ensure_ascii=False,separators=(",",":"),sort_keys=True)
    save(dest/"episodes.jsonl","".join(compact(r)+"\n" for r in metadata))
    save(dest/"blocks.jsonl","".join(compact(b)+"\n" for r in metadata for b in blocks_for(r)))
    split_set=lambda split,field: {r[field] for r in metadata if r["split"]==split}
    for field in ("first_rgb_sha256","route_family","geometry_hash"):
        sets=[split_set(s,field) for s in ("train","val","test")]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    audit=dict(episodes=len(metadata),frames=sum(r["frames"] for r in metadata),two_action_blocks=6*len(metadata),
               games=Counter(r["game"] for r in metadata),groups=len(openings),splits=per_split,
               matched_rule_pairs=len(pairs),pairs_changing_events=event_changes,pairs_changing_completion=goal_changes,
               ferry_wins_by_rule=[sum(r["states"][-1][-1] for r in metadata if r["game"]=="ferry" and r["mode"]==m) for m in (0,1)],
               episode_sha256=sha(dest/"episodes.jsonl"),block_sha256=sha(dest/"blocks.jsonl"),
               sha_verified_videos=len(metadata),ferry_source=json.loads((extra/"audit.json").read_text(encoding="utf8")))
    save(dest/"audit.json",json.dumps(audit,ensure_ascii=False,indent=2))
    if args.archive:
        archive=args.root/"six-games-v2.zip"
        zip_release(dest,archive)
        result=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),manifest=audit["episode_sha256"])
        save(args.root/"six-games-v2-receipt.json",json.dumps(result,indent=2))
    print(json.dumps(audit),flush=True)


if __name__=="__main__":main()
