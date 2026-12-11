"""Build grouped counterfactual episodes and the two-action manifest."""
import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import classic
import navigation

GAMES=("cloister","freight","garden","ferry","ruins","marsh")
SPLITS={"train":48,"val":8,"test":8}
SCHEMA={
 "cloister":["bell_released","guard_approaches","guard_retreats","gate_opens",None,"player_exits"],
 "freight":["magnet_on","crate_pulled","crate_pushed","belt_armed","dispatch","delivery"],
 "garden":["valve_turned","water_toward","water_opposite","plant_blooms","flower_picked","harvest_goal"],
 "ferry":["flag_raised","boat_toward","boat_opposite","boat_docks","player_boards","sails_away"],
 "ruins":["rune_pressed","gold_gate_opened","violet_gate_opened","passed_gate","blocked_attempt","exit_reached"],
 "marsh":["vortex_entered","current_to_arrow","current_against_arrow","reached_mooring","blocked_attempt","safe_harbor_reached"],
}

def jd(obj):return json.dumps(obj,ensure_ascii=False,separators=(",",":"),sort_keys=True)
def digest(s):return hashlib.sha256(s.encode() if isinstance(s,str) else s).hexdigest()

def store(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf-8")
    os.replace(tmp,path)

def specifications():
    rows=[]
    for gi,g in enumerate(GAMES):
        counts=Counter();used_geometry=set()
        for n in range(150000):
            seed=843913+gi*200003+n
            if g in ("ruins","marsh"):
                L=navigation.layout(g,seed)
                if L is None:continue
                geometry=digest(jd([g,L["floor"],L["station"],L["gates"]]))
                family=digest(jd([g,L["choices"]]))
            else:
                L=classic.layout(g,seed)
                if L is None:continue
                geometry=digest(jd([g,L["initial"],L["switch"],L["receiver"],L["goal"],L["mirror"],L["commands"]]))
                family=digest(jd([g,L["commands"],L["primary"],L["secondary"]]))
            bucket=int(family[:8],16)%8
            split="test" if bucket==0 else "val" if bucket==1 else "train"
            if counts[split]>=SPLITS[split] or geometry in used_geometry:continue
            idx=counts[split]; counts[split]+=1;used_geometry.add(geometry)
            rows.append(dict(group=f"{g}-{split}-{idx:03}",game=g,split=split,layout=L,
                             geometry_hash=geometry,route_family=family))
            if all(counts[k]==v for k,v in SPLITS.items()):break
        if counts!=SPLITS:raise ValueError((g,counts))
    return rows

def encode(ims,folder):
    dest=folder/"video.mp4";tmp=folder/"video.partial.mp4"
    cmd=["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","256x256","-r","4","-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-qp","13","-g","1","-bf","0","-threads","1","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    src=np.stack([np.asarray(im) for im in ims])
    subprocess.run(cmd,input=src.tobytes(),check=True)
    decoded=subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-threads","1","-i",str(tmp),"-threads","1","-pix_fmt","rgb24","-f","rawvideo","pipe:1"],check=True,stdout=subprocess.PIPE).stdout
    raw=np.frombuffer(decoded,dtype=np.uint8).reshape(-1,256,256,3)
    if raw.shape!=src.shape:raise AssertionError((raw.shape,src.shape))
    mse=np.mean((raw.astype(np.float32)-src.astype(np.float32))**2,axis=(1,2,3))
    worst=float(np.max(mse))
    if worst>80:raise ValueError(("excess compression or frame misalignment",worst))
    Image.fromarray(raw[0]).save(folder/"first.png")
    os.replace(tmp,dest)
    return dict(frames=len(raw),first_rgb_sha256=digest(raw[0].tobytes()),video_sha256=digest(dest.read_bytes()),
                decoded_rgb_sha256=digest(decoded),minimum_frame_psnr_db=round(10*np.log10(255**2/max(worst,1e-8)),2))

def block(record, states, labels, start):
    lo=start*4
    return dict(id=record["id"]+f"-s{start+1:02}",episode=record["id"],group=record["group"],split=record["split"],game=record["game"],
                segment=start//4,k=(start%4)//2,input=dict(video=record["video"],anchor_frame=lo,rule=record["rule"],actions=record["actions"][start:start+2],xy=record["xy"][lo:lo+9]),
                target=dict(frames=list(range(lo+1,lo+9)),events=labels[start:start+2],states=states[lo+1:lo+9],
                            observed_xy=record["observed_xy"][lo+1:lo+9]))

def build_group(arg):
    output, spec=arg;group=spec["group"];g=spec["game"];where=Path(output)/"groups"/group;where.mkdir(parents=True,exist_ok=True)
    receipt=where/"complete.json"
    if receipt.is_file():return json.loads(receipt.read_text(encoding="utf8"))
    nav=g in ("ruins","marsh")
    variants=("route1","route2","miss") if nav else ("full","omit","short")
    rows=[];blks=[]
    for case in variants:
        pair=[]
        for mode in (0,1):
            ims,rec=(navigation if nav else classic).episode(g,spec["layout"],case,mode)
            name=f"{group}-{case}-r{mode}"
            folder=where/(case+f"-r{mode}");folder.mkdir(exist_ok=True)
            assert len(ims)==len(rec["states"])==len(rec["observed_xy"])==len(rec["xy"])==49
            assert len(rec["actions"])==12 and all(-1e-5<=x<=1+1e-5 for xy in rec["xy"] for x in xy)
            verified=encode(ims,folder)
            rel=folder.relative_to(output).as_posix()
            labels=[[0]*6 for _ in range(12)]
            for e in rec["pulses"]:
                assert 1<=e["frame"]<=48
                labels[(e["frame"]-1)//4][e["column"]]=1
            row=dict(id=name,group=group,game=g,case=case,mode=mode,split=spec["split"],video=rel+"/video.mp4",first=rel+"/first.png",
                     route_family=spec["route_family"],geometry_hash=spec["geometry_hash"],events=labels,**rec,**verified)
            store(folder/"episode.json",row)
            blks.extend(block(row,row["states"],labels,k) for k in range(0,12,2))
            rows.append(row);pair.append(row)
        assert pair[0]["first_rgb_sha256"]==pair[1]["first_rgb_sha256"]
        assert pair[0]["actions"]==pair[1]["actions"] and pair[0]["xy"]==pair[1]["xy"] and pair[0]["rule"]!=pair[1]["rule"]
    assert len({r["first_rgb_sha256"] for r in rows})==1
    if not any(row["states"][-1][-1] for row in rows):raise ValueError((group,"no successful route"))
    if all(row["states"][-1][-1] for row in rows):raise ValueError((group,"no negative"))
    store(where/"spec.json",spec)
    store(where/"blocks.json",blks)
    result=dict(group=group,game=g,split=spec["split"],videos=len(rows),blocks=len(blks),complete=True,
                successes=sum(r["states"][-1][-1] for r in rows),videos_verified_by_decoding=len(rows))
    store(receipt,result)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument("output",type=Path);ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--groups-per-game",type=int);ap.add_argument("--plan-only",action="store_true");args=ap.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    specs=specifications()
    # Interleave games to make an inspectable cross-game preview available immediately.
    specs=sorted(specs,key=lambda s:(("train","val","test").index(s["split"]),s["group"].split("-")[-1],GAMES.index(s["game"])))
    if args.groups_per_game:specs=[s for s in specs if s["split"]=="train" and int(s["group"].split("-")[-1])<args.groups_per_game]
    store(output/"layout-plan.json",specs);store(output/"event-vocabulary.json",SCHEMA)
    print("planned",len(specs),"groups",len(specs)*6,"videos",flush=True)
    if args.plan_only:return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(build_group,[(output,s) for s in specs]),1):
            if i<=6 or i%16==0: print("completed",i,len(specs),result["group"],flush=True)
    episodes=[];blocks=[]
    for spec in specs:
        root=output/"groups"/spec["group"]
        episodes.extend(json.loads(p.read_text(encoding="utf8")) for p in sorted(root.glob("*/episode.json")))
        blocks.extend(json.loads((root/"blocks.json").read_text(encoding="utf8")))
    for name,records in [("episodes",episodes),("blocks",blocks)]:
        p=output/(name+".jsonl");tmp=p.with_suffix(".tmp");tmp.write_text("".join(jd(r)+"\n" for r in records),encoding="utf8");os.replace(tmp,p)
    store(output/"receipt.json",dict(episodes=len(episodes),blocks=len(blocks),groups=len(specs),frames=sum(r["frames"] for r in episodes),
            by_game=Counter(r["game"] for r in episodes),by_split=Counter(r["split"] for r in episodes),won=Counter(r["game"] for r in episodes if r["states"][-1][-1]),
            min_frame_psnr=min(r["minimum_frame_psnr_db"] for r in episodes),event_vocab=SCHEMA))

if __name__=="__main__":main()
