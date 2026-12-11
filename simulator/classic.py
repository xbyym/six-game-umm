"""Expanded layouts and native actor performances on the four established gameplay stages."""
import itertools
import random
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps
import game_world as world

HERE=Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("UMM_RUNTIME") or HERE.parent/"runtime").expanduser().resolve() / "assets"
ART = ASSETS / "art"
TAKES = ASSETS / "takes"
from blockout import Painter, W, H

TARGETS={"npc":(51,72),"player":(49,72),"crate":(52,51),"boat":(93,65),"sprout":(29,24),"bell":(22,24)}
ACTORS={"courier-walk":"player","guard-walk":"npc","guard-recoil":"npc","crate-shift":"crate","leaves-open":"sprout","hull-turn":"boat"}
SIZE=256


def layout(game,seed):
    rng=random.Random(seed)
    sx=rng.choice((3,4)) if game=="garden" else rng.choice((2,3))
    sy=4
    switch=(sx,sy)
    mirror=bool(rng.randrange(2))
    receiver=rng.choice((2,6))
    goal={"cloister":(6,4),"freight":(5,4),"garden":(receiver,3),"ferry":(2,3)}[game]
    start=rng.choice([p for p in itertools.product(range(1,7),range(3,7)) if 1<=sum(abs(a-b) for a,b in zip(p,switch))<=3 and p!=goal])
    approach=world.route(start,switch,bool(rng.randrange(2)))
    approach.insert(rng.randrange(len(approach)+1),"wait") if rng.randrange(2) else None
    primary=len(approach)
    button="use_item" if game in ("freight","cloister") else "interact"
    dest=(5,4) if game=="cloister" else goal
    commands=approach+[button]+world.route(switch,dest,bool(rng.randrange(2)))
    # Delay the final input sufficiently for the guard, water, crate or boat to arrive.
    finish_step=max(len(commands),primary+4,rng.choice((8,9,10)))
    if finish_step>10:return None
    commands+=["wait"]*(finish_step-len(commands))
    finish={"cloister":"right","freight":"interact","garden":"use_item","ferry":"interact"}[game]
    commands.append(finish)
    commands+=["wait"]*(12-len(commands))
    return dict(game=game,variant=seed,mirror=mirror,switch=switch,initial=start,receiver=receiver,
                goal=goal,primary=primary,secondary=finish_step,commands=commands,
                offset_x=round(rng.uniform(-.036,.036),4),offset_y=round(rng.uniform(-.025,.02),4))


def to_square(im):
    pic=Image.new("RGB",(256,256),(22,28,34))
    pic.paste(im.resize((256,146),Image.Resampling.LANCZOS),(0,55))
    return pic


def norm(p):
    return [round(p[0],6),round((55+146*p[1])/256,6)]


@lru_cache(None)
def sprite(name):
    with Image.open(ART/"sprites"/(name+".png")) as orig:
        im=orig.convert("RGBA")
    im.thumbnail(TARGETS[name],Image.Resampling.LANCZOS)
    return im


@lru_cache(maxsize=760)
def take(key,index,mirror=False):
    index=min(106,max(0,int(index)))
    folder=TAKES/key
    with Image.open(folder/"000.png") as start:
        w,h=TARGETS[ACTORS[key]]
        fit=min(w/start.width,h/start.height)
    with Image.open(folder/f"{index:03d}.png") as orig:
        im=orig.convert("RGBA")
        im=im.resize((max(1,round(im.width*fit)),max(1,round(im.height*fit))),Image.Resampling.LANCZOS)
    return ImageOps.mirror(im) if mirror else im


@lru_cache(None)
def atlas():
    with Image.open(ART/"background-atlas.png") as source:return source.convert("RGB")


def episode(game,L,arm,mode):
    controls=L["commands"].copy()
    if arm=="omit":controls[L["primary"]]="wait"
    if arm=="short":controls[L["secondary"]]="wait"
    plan=world.shot(game,L["variant"],"v2",spec=L,commands=controls,rule_mode=mode)
    sprites={k:sprite(k) for k in TARGETS}
    renderer=Painter(L,atlas(),True,sprites)
    if game=="garden":renderer.flower=lambda *args:None
    indices=[0]
    for step in plan["steps"]:
        begin,end=step["frames"]
        indices.extend([begin+((end-begin+1)*j+3)//4-1 for j in range(1,5)])
    selected=set(indices)
    previous=plan["frames"][0]
    moves=0
    facing=-1
    images=[]
    path=[]
    states=[]
    event_track=[]
    requested=world.xy(L["initial"],L)
    intended=[norm(requested)]
    for st in plan["steps"]:
        dx,dy=world.MOVE.get(st["action"]["move"],(0,0))
        origin=requested
        requested=(origin[0]+.122*dx,origin[1]+.148*dy)
        intended.extend(norm(world.mix(origin,requested,i/4)) for i in range(1,5))
    for i,s in enumerate(plan["frames"]):
        dx=s["p"][0]-previous["p"][0]
        if abs(dx)+abs(s["p"][1]-previous["p"][1])>.0003:
            moves+=1
            if abs(dx)>.001:facing=1 if dx>0 else -1
        if i not in selected:
            previous=s
            continue
        dt=s["phase"]
        sprites["player"]=take("courier-walk",moves,facing>0) if moves else sprite("player")
        if game=="cloister" and dt>=14:
            side=(1 if mode else -1)*(-1 if L["mirror"] else 1)
            sprites["npc"]=take("guard-recoil" if mode else "guard-walk",min(dt-14,83),side>0)
        if game=="freight" and dt>=5:sprites["crate"]=take("crate-shift",dt-4)
        if game=="ferry" and dt>=4:sprites["boat"]=take("hull-turn",dt-3)
        if game=="garden":
            sprites["sprout"]=take("leaves-open",26+int(max(0,dt-36)*1.5)) if s["powered"] and not s["reward"] else sprite("sprout")
        pic=renderer.frame(s,previous)
        if game=="garden" and s["reward"]:
            bloom=take("leaves-open",106)
            head=bloom.crop((0,0,bloom.width,round(bloom.height*.53)))
            pic.paste(head,(round(s["p"][0]*W+14-head.width/2),round(s["p"][1]*H-29-head.height/2)),head)
        images.append(to_square(pic))
        path.append(norm(s["p"]))
        states.append([bool(s[k]) for k in ("active","arrived","powered","won")])
        previous=s
    for e in plan["events"]:
        kind=e["kind"]
        c={"primary":0,"arrival":1+mode,"enable":3,"finish":4,"completion":5}[e["rule"]]
        f=next(j for j,v in enumerate(indices) if v>=e["frame"])
        event_track.append(dict(frame=f,source_frame=e["frame"],column=c,name=kind))
        if game=="garden" and kind=="flower_picked":
            event_track.append(dict(frame=f,source_frame=e["frame"],column=5,name="harvest_goal_reached"))
    return images,dict(rule="".join(plan["rules"]),actions=[s["action"] for s in plan["steps"]],
                       xy=intended,observed_xy=path,states=states,pulses=event_track,source_indices=indices,
                       source="H3 isolated actor takes composited onto a controlled stage; deterministic rule outcomes")
