"""Two directional-key games with physical obstructions, switches, currents and exits."""
from collections import deque
import math
import random

from PIL import Image, ImageDraw
from classic import take

CELL=26
ORIGIN=11
DIRECTIONS={"left":(-1,0),"right":(1,0),"up":(0,-1),"down":(0,1),"wait":(0,0)}
VEC={v:k for k,v in DIRECTIONS.items()}
GOLD=(255,198,66)
VIOLET=(186,120,238)

def transform(pos,orientation):
    x,y=pos
    if orientation>=4:x=8-x
    for _ in range(orientation%4):x,y=8-y,x
    return x,y

def position(p):
    return ((ORIGIN+(p[0]+.5)*CELL)/256,(ORIGIN+(p[1]+.5)*CELL)/256)

def center(p):
    x,y=position(p)
    return round(256*x),round(256*y)

def move(pos,vec):
    return (pos[0]+vec[0],pos[1]+vec[1])

def path(a,b,cells,rng,forbid=()):
    queue=deque([(a,[])])
    seen={a,*forbid}
    while queue:
        p,steps=queue.popleft()
        if p==b:return steps
        dirs=list(DIRECTIONS)[:4];rng.shuffle(dirs)
        for d in dirs:
            q=move(p,DIRECTIONS[d])
            if q in cells and q not in seen:
                seen.add(q);queue.append((q,steps+[d]))
    return None

def layout(game,seed):
    rng=random.Random(seed)
    if game=="ruins":
        start=rng.choice([(1,6),(1,5),(2,7),(1,7),(2,6),(1,4)])
        sensor=(2,5); gates=[(5,3),(5,6)]; exits=[(6,3),(6,6)]
        floor={(x,y) for x in range(1,5) for y in range(3,8)}
        protected={start,sensor,(3,5),(4,5),(4,4),(4,3),(4,6),(3,6),(2,6),*gates,*exits}
        floor.update(gates+exits+[(7,3),(7,6),(2,2),(3,2),(6,2),(6,7)])
        for p in sorted(floor-protected):
            if rng.random()<.18:floor.discard(p)
        platecolor=rng.randrange(2)
        entry=path(start,sensor,floor,rng)
        choices=[]
        for g in gates:
            if entry is None:return None
            pre=path(sensor,(4,g[1]),floor,rng,forbid=gates)
            if pre is None:return None
            choices.append(entry+pre+["right","right"])
        miss=path(start,(4,gates[0][1]),floor,rng,forbid=[sensor,*gates])
        if miss is None:return None
        choices.append(miss+["right","right"])
    else:
        start=rng.choice([(1,6),(2,6),(1,5),(1,4),(2,7),(2,5)])
        sensor=(3,4);gates=[(3,2),(3,6)];exits=[(6,4)]
        floor={(1,y) for y in range(3,8)} | {(2,y) for y in range(3,8)}
        floor.update({sensor,(3,3),(3,5),(6,3),(6,4),(6,5),(7,4)})
        floor.update((x,y) for x in range(3,8) for y in (2,6))
        # Optional spits and side piers vary the actual collision map.
        for p in [(1,2),(2,2),(7,3),(7,5),(1,1),(2,1),(3,1),(4,1),(5,1),(6,1),
                  (7,1),(3,7),(4,7),(5,7),(6,7),(7,7),(1,8),(2,8),(7,4)]:
            if rng.randrange(2) and any(move(p,d) in floor for d in list(DIRECTIONS.values())[:4]):
                floor.add(p)
        platecolor=rng.randrange(2)
        entry=path(start,sensor,floor,rng,forbid=gates)
        if entry is None:return None
        choices=[entry+["right"]*3+["down"]*2,entry+["right"]*3+["up"]*2]
        miss=path(start,(2,4),floor,rng,forbid=[sensor,*gates])
        if miss is None:return None
        choices.append(miss+["wait","up","right","right","right","right"])
    delay=rng.randrange(3)
    if max(map(len,choices))+delay>12:return None
    choices=[["wait"]*delay+c+["wait"]*(12-delay-len(c)) for c in choices]
    return dict(game=game,variant=seed,orientation=rng.randrange(8),initial=start,station=sensor,
                gates=gates,exits=exits,floor=sorted(floor),color=platecolor,choices=choices)

def square(d,p,inset,fill,outline=None):
    x,y=center(p);r=CELL//2
    d.rectangle((x-r+inset,y-r+inset,x+r-1-inset,y+r-1-inset),fill=fill,outline=outline)

def decorate(L):
    rng=random.Random(L["variant"]); scene=L["game"]; ori=L["orientation"]
    floor=set(map(tuple,L["floor"])); im=Image.new("RGB",(256,256),(36,37,43) if scene=="ruins" else (48,74,80))
    d=ImageDraw.Draw(im)
    for y in range(9):
        for x in range(9):
            p=transform((x,y),ori);cx,cy=center(p);u=rng.randrange(-7,8)
            if (x,y) in floor:
                stone=scene=="ruins"; bridge=not stone and x>=3 and y in (2,6)
                col=(125+u,124+u,105+u) if stone else (157+u,119+u,72+u) if bridge else (115+u,153+u,115+u)
                square(d,p,0,col)
                if stone:
                    d.line((cx-13,cy-12,cx+11,cy-12),fill=(160+u,153+u,130+u))
                    d.line((cx-11,cy+11,cx+12,cy+11),fill=(94+u,99+u,84+u))
                    if rng.randrange(3)==0:d.line((cx-6,cy-6,cx-4,cy-2,cx-1,cy-1),fill=(104,109,95))
                elif bridge:
                    for j in (-9,-3,4,10):d.line((cx-12,cy+j,cx+12,cy+j),fill=(116+u,82+u,51+u))
                    d.ellipse((cx-10,cy-9,cx-8,cy-7),fill=(79,64,53))
                else:
                    for _ in range(5):
                        a,b=rng.randint(-10,10),rng.randint(-10,10)
                        d.line((cx+a,cy+b,cx+a+1,cy+b-2),fill=(97+u,137+u,94+u))
            elif scene=="ruins":
                square(d,p,0,(59+u,68+u,66+u))
                for j in (-11,1):
                    d.rectangle((cx-12,cy+j,cx+11,cy+j+9),fill=(76+u,88+u,82+u),outline=(52,63,60))
                    d.line((cx+(-3 if j>0 else 5),cy+j,cx+(-3 if j>0 else 5),cy+j+9),fill=(55,65,62))
                if rng.randrange(3)==0:d.ellipse((cx-8,cy-7,cx-2,cy-3),fill=(83,111,76))
            else:
                square(d,p,0,(58+u,114+u,135+u))
                for _ in range(3):
                    a,b=rng.randint(-10,6),rng.randint(-10,9)
                    d.line((cx+a,cy+b,cx+a+4,cy+b,cx+a+6,cy+b-1),fill=(89+u,153+u,166+u))
    for q in L["exits"]:
        x,y=center(transform(q,ori))
        d.ellipse((x-8,y-4,x+8,y+7),fill=(96,94,71),outline=GOLD)
        d.line((x-3,y-8,x-3,y+5),fill=(57,48,42),width=2)
        d.polygon([(x-2,y-8),(x+7,y-6),(x-2,y-3)],fill=(255,217,109))
    return im

def render_frame(base,L,player,moving,face,age,opened,crossed,won,blocked):
    im=base.copy();d=ImageDraw.Draw(im);ori=L["orientation"]
    sensor=transform(L["station"],ori);x,y=center(sensor)
    if L["game"]=="ruins":
        c=(GOLD,VIOLET)[L["color"]]
        d.polygon([(x,y-10),(x+11,y),(x,y+8),(x-11,y)],fill=c if opened is not None else (96,93,76),outline=c)
        d.ellipse((x-3,y-3,x+3,y+3),outline=(253,238,208),width=2)
        for idx,g in enumerate(L["gates"]):
            p=transform(g,ori);gx,gy=center(p); gc=(GOLD,VIOLET)[idx]
            if opened==idx:
                d.line((gx-11,gy+6,gx+11,gy+6),fill=gc,width=2)
                for dx in (-9,9):d.rectangle((gx+dx-1,gy-10,gx+dx+1,gy+5),fill=gc)
            else:
                d.rectangle((gx-10,gy-10,gx+10,gy+7),fill=(55,63,64),outline=gc,width=2)
                for dx in (-6,0,6):d.line((gx+dx,gy-9,gx+dx,gy+6),fill=gc,width=2)
    else:
        d.ellipse((x-11,y-11,x+11,y+11),fill=(48,110,141),outline=(154,225,230),width=2)
        target=transform(L["gates"][L["color"]],ori);dx=(target[0]-sensor[0])//2;dy=(target[1]-sensor[1])//2
        d.line((x-5*dx,y-5*dy,x+5*dx,y+5*dy),fill=(252,221,118),width=3)
        d.polygon([(x+8*dx,y+8*dy),(x+2*dx-3*dy,y+2*dy+3*dx),(x+2*dx+3*dy,y+2*dy-3*dx)],fill=GOLD)
        if opened is not None:
            dest=center(transform(L["gates"][opened],ori))
            d.line((x,y,*dest),fill=(169,224,232),width=3)
            d.ellipse((dest[0]-6,dest[1]-3,dest[0]+6,dest[1]+3),outline=(218,239,225))
    x,y=center(player)
    if won:
        d.ellipse((x-11,y-3,x+11,y+8),outline=GOLD,width=2)
    if blocked:
        d.line((x-8,y+5,x+8,y+5),fill=(246,130,98),width=2)
    person=take("courier-walk",min(106,age*2) if moving or age else 0,face>0)
    scale=min(21/person.width,28/person.height)
    person=person.resize((max(1,round(person.width*scale)),max(1,round(person.height*scale))),Image.Resampling.LANCZOS)
    im.paste(person,(x-person.width//2,y+5-person.height),person)
    return im

def episode(game,L,condition,mode):
    ori=L["orientation"]; floor=set(map(tuple,L["floor"]));gates=list(map(tuple,L["gates"]));exits=list(map(tuple,L["exits"]))
    cmds=L["choices"][("route1","route2","miss").index(condition)]
    player=tuple(L["initial"]); request=transform(player,ori);station=tuple(L["station"])
    opened=None;crossed=False;won=False;age=0;face=-1;events=[];base=decorate(L)
    actions=[];intended=[position(request)];observed=[position(request)];states=[[False]*4]
    imgs=[render_frame(base,L,request,False,face,age,None,False,False,False)]
    def event(f,col,name):events.append(dict(frame=f,source_frame=f,column=col,name=name))
    for j,cmd in enumerate(cmds):
        previous=player;vec=DIRECTIONS[cmd];dest=move(player,vec);screen=transform(player,ori)
        projected=transform(move(player,vec),ori); dv=(projected[0]-screen[0],projected[1]-screen[1])
        actions.append(dict(move=VEC[dv],button="none"));req_to=(max(0,min(8,request[0]+dv[0])),max(0,min(8,request[1]+dv[1])))
        reject=dest not in floor or (game=="ruins" and dest in gates and opened!=gates.index(dest))
        if reject:dest=player
        activating=opened is None and dest==station and dest!=previous
        incoming=dest; chosen=L["color"]^mode
        if activating and game=="marsh":dest=gates[chosen]
        for sub in range(1,5):
            f=4*j+sub
            if activating and sub==(2 if game=="marsh" else 4):
                opened=chosen
                event(f,0,"vortex_entered" if game=="marsh" else "rune_pressed")
                kind=(("current_to_buoy_arrow","current_against_buoy_arrow")[mode] if game=="marsh" else ("gold_gate_opened","violet_gate_opened")[chosen])
                event(f,1+(mode if game=="marsh" else chosen),kind)
            if activating and game=="marsh":
                a,b,t=(previous,incoming,sub/2) if sub<=2 else (incoming,dest,(sub-2)/2)
            else:a,b,t=previous,dest,sub/4
            pos=transform((a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t),ori)
            if sub==4:
                if not crossed and ((game=="ruins" and dest in gates) or (game=="marsh" and opened is not None and dest[0]==6 and dest[1] in (2,6))):
                    crossed=True;event(f,3,"passed_gate" if game=="ruins" else "reached_mooring")
                if not won and dest in exits and crossed:
                    won=True;event(f,5,"exit_reached" if game=="ruins" else "safe_harbor_reached")
                if reject and cmd!="wait":event(f,4,"blocked_attempt")
            walking=previous!=dest
            if walking:age+=1
            if dv[0]:face=dv[0]
            imgs.append(render_frame(base,L,pos,walking,face,age,opened,crossed,won,reject and cmd!="wait"))
            observed.append(position(pos));intended.append(position((request[0]+(req_to[0]-request[0])*sub/4,request[1]+(req_to[1]-request[1])*sub/4)))
            states.append([opened is not None,opened is not None,crossed,won])
        player=dest;request=req_to
    rules={"ruins":["踩到纹章机关时，同色闸门打开。","踩到纹章机关时，异色闸门打开。"],"marsh":["踏入水涡后，水流沿浮标箭头将玩家推两格。","踏入水涡后，水流逆浮标箭头将玩家推两格。"]}
    goal="穿过开启的闸门，到黄旗下通关。" if game=="ruins" else "经过系缆桩，到黄旗码头上岸。"
    return imgs,dict(rule=rules[game][mode]+goal,actions=actions,xy=intended,observed_xy=observed,states=states,pulses=events,
                     source_indices=list(range(49)),source="Procedural navigable terrain and rule dynamics with a composited H3 courier performance")
