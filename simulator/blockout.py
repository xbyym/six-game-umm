"""Frame-aligned blockouts and a single art-directed first frame per initial state."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from games import GAMES, NFRAMES, FPS, shot, xy

W,H=672,384
INK=(34,38,44)
ART={
 'player':(42,105,215),'npc':(216,92,42),'bell':(247,194,56),'magnet':(235,75,71),
 'crate':(211,110,53),'boat':(217,123,49),'water':(50,191,239),'flower':(228,70,162),
 'handle':(230,176,73),'plate':(160,106,202),'on':(90,216,139),'off':(68,71,76),
 'dark':(59,65,69),'light':(213,202,166),'green':(75,140,81),'skin':(235,186,134)}
MAT={
 'player':(198,206,215),'npc':(145,149,153),'bell':(248,245,224),'magnet':(183,179,178),
 'crate':(153,151,148),'boat':(170,169,167),'water':(194,207,213),'flower':(217,206,215),
 'handle':(213,209,200),'plate':(124,123,128),'on':(245,244,237),'off':(75,77,81),
 'dark':(89,92,96),'light':(197,197,191),'green':(137,145,138),'skin':(203,204,201)}

def rgb(v,k):return tuple(min(255,max(0,round(x*k))) for x in v)
def px(p):return round(p[0]*W),round(p[1]*H)
def at(L,x,y):return px(xy((x,y),L))


class Painter:
    def __init__(self,L,atlas,style,sprites=None):
        self.L=L;self.g=L['game'];self.style=style;self.c=ART if style else MAT
        self.sprites=sprites or {}
        if style:
            i=GAMES.index(self.g);w,h=atlas.size;j=i%2;k=i//2
            self.base=atlas.crop((w*j//2+3,h*k//2+3,w*(j+1)//2-3,h*(k+1)//2-3)).resize((W,H),Image.Resampling.LANCZOS)
            if L['mirror']:self.base=ImageOps.mirror(self.base)
            self.base=ImageEnhance.Color(self.base).enhance(.88+.055*(L['variant']%5))
        else:
            self.base=Image.new('RGB',(W,H),(151,154,156))
            d=ImageDraw.Draw(self.base);d.rectangle((0,0,W,75),fill=(102,105,108))
            for i in range(11):d.rectangle((i*69,10,i*69+13,74),fill=(128,130,132))
            for y in range(80,H,46):d.line((0,y,W,y),fill=(144,147,149))
            if self.g=='ferry':d.rectangle((0,75,W,207),fill=(113,121,125))
        d=ImageDraw.Draw(self.base)
        station=at(L,*L['switch']);goal=at(L,*L['goal']);receiver=at(L,L['receiver'],2)
        def tile(x,y,w,h,color):
            d.polygon([(x-w,y),(x,y-h),(x+w,y),(x,y+h)],fill=color,outline=rgb(color,.58),width=2)
        if self.g in ('cloister','freight'):
            tile(*receiver,39,14,self.c['plate'])
        if self.g=='cloister':
            tile(*station,25,9,self.c['light'])
            for q in (-1,1):
                x,y=goal;d.rectangle((x+q*31-4,y-64,x+q*31+4,y+4),fill=self.c['dark'])
                d.ellipse((x+q*31-6,y-69,x+q*31+6,y-57),fill=self.c['light'])
        if self.g=='freight':
            x,y=receiver;d.rectangle((x-32,y-73,x+32,y-19),fill=self.c['dark'],outline=INK,width=2)
            for yy in range(y-68,y-18,10):d.line((x-27,yy,x+26,yy),fill=self.c['light'],width=2)
            tile(*station,26,10,self.c['light']);x,y=goal
            d.rounded_rectangle((x-19,y-32,x+19,y+4),4,fill=self.c['dark'],outline=INK,width=2)
        if self.g=='garden':
            for u in [2,6]:
                x,y=at(L,u,2)
                d.ellipse((x-37,y-6,x+37,y+18),fill=(83,68,56) if style else (105,105,104),outline=self.c['light'],width=3)
                a=at(L,4,2.75);d.line([a,(a[0],y),(x,y)],fill=self.c['dark'],width=8)
                d.line([a,(a[0],y),(x,y)],fill=self.c['light'],width=3)
        if self.g=='ferry':
            for u in [2,6]:
                x,y=at(L,u,2.8);d.rectangle((x-27,y-19,x+27,y+47),fill=(155,119,77) if style else (156,156,153),outline=self.c['dark'],width=3)
                for yy in range(y-15,y+45,10):d.line((x-25,yy,x+25,yy),fill=self.c['dark'],width=2)
        # Static scene props encode the purpose and location of the player's decision.
        if self.g in ('garden','ferry'):
            x,y=station
            d.line((x+19,y+2,x+19,y-45),fill=self.c['dark'],width=5)
            if self.g=='garden':
                d.ellipse((x+7,y-46,x+31,y-22),outline=self.c['handle'],width=5)
        if self.g=='freight':
            x,y=station
            d.arc((x+7,y-38,x+32,y-10),0,180,fill=self.c['magnet'],width=6)

    def person(self,d,x,y,coat,f,moving,active):
        c=self.c;stride=round(4*math.sin(f*.55)) if moving else 0
        d.ellipse((x-16,y-3,x+16,y+5),fill=(87,89,85))
        d.line((x-5,y-13,x-7-stride,y),fill=INK,width=5);d.line((x+5,y-13,x+7+stride,y),fill=INK,width=5)
        d.polygon([(x-8,y-41),(x+7,y-42),(x+16,y-12),(x+9,y-9),(x-15,y-11)],fill=coat,outline=rgb(coat,.53),width=2)
        d.line((x-5,y-37,x-8,y-16),fill=rgb(coat,1.29),width=3)
        d.ellipse((x-8,y-51,x+8,y-35),fill=c['skin'],outline=INK,width=2)
        d.pieslice((x-10,y-55,x+10,y-34),180,360,fill=rgb(coat,.68),outline=INK)
        d.line((x+7,y-31,x+(19 if active else 13),y-(31 if active else 18)),fill=coat,width=5)
        d.ellipse((x+(16 if active else 10),y-(34 if active else 21),x+(21 if active else 15),y-(28 if active else 15)),fill=c['skin'])

    def frame(self,s,prev):
        L=self.L;g=self.g;c=self.c;im=self.base.copy();d=ImageDraw.Draw(im);f=s['f']
        p=px(s['p']);q=px(s['q']);rx,ry=at(L,L['receiver'],2);gx,gy=at(L,*L['goal'])
        sx,sy=at(L,*L['switch'])
        def sprite(key,point,offset=(0,0)):
            img=self.sprites.get(key)
            if img is None:return False
            x,y=point
            im.paste(img,(round(x-img.width/2+offset[0]),round(y-img.height+offset[1])),img)
            return True
        if g in ('cloister','freight') and s['powered']:
            d.ellipse((rx-37,ry-12,rx+37,ry+12),outline=c['on'],width=5)
        if g=='cloister':
            if not s['powered']:
                for dx in range(-24,25,8):d.rounded_rectangle((gx+dx-2,gy-58,gx+dx+2,gy+1),2,fill=c['dark'],outline=INK)
                d.line((gx-29,gy-40,gx+29,gy-40),fill=c['light'],width=4)
            else:
                d.line((gx-29,gy-59,gx+29,gy-59),fill=c['on'],width=5)
            nx,ny=px(s['npc'])
            if not sprite('npc',(nx,ny)):self.person(d,nx,ny,c['npc'],f,prev['npc']!=s['npc'],False)
        if g=='freight':
            lamp=c['on'] if s['powered'] else c['off']
            d.ellipse((gx-10,gy-30,gx+10,gy-10),fill=lamp,outline=INK,width=2)
            if s['active']:d.ellipse((sx+9,sy-38,sx+27,sy-20),fill=c['magnet'] if self.style else c['on'],outline=INK,width=2)
            x,y=q
            if not sprite('crate',q,(0,4)):
                d.rounded_rectangle((x-20,y-31,x+20,y+3),3,fill=c['crate'],outline=INK,width=3)
                d.polygon([(x-20,y-31),(x-10,y-40),(x+24,y-40),(x+20,y-31)],fill=rgb(c['crate'],1.20),outline=INK)
                d.line((x-14,y-26,x+12,y-3),fill=c['light'],width=3);d.line((x+13,y-26,x-13,y-4),fill=c['light'],width=3)
        if g=='garden':
            mature=s['powered'] and not s['reward'];height=34 if mature else 13
            if not sprite('sprout',(rx,ry),(0,5)):
                d.line((rx,ry+4,rx,ry-height),fill=c['green'],width=6)
                for dx,dy in [(-11,-7),(9,-5)]:d.ellipse((rx+dx-6,ry+dy-4,rx+dx+6,ry+dy+2),fill=c['green'])
            if mature:self.flower(d,rx,ry-height,c)
            knob=(sx+19,sy-34);side=(-1 if not L['mirror'] else 1)
            tilt=(0 if s['active'] else 10)
            d.line((knob,(knob[0]+side*19,knob[1]-tilt)),fill=c['handle'],width=6)
            if s['active']:
                start=at(L,4,2.75)
                corner=at(L,4,2)
                channel=[start,q] if s['phase']<=14 else [start,corner,q]
                d.line(channel,fill=c['water'],width=9);d.ellipse((q[0]-7,q[1]-6,q[0]+7,q[1]+6),fill=rgb(c['water'],1.09))
        if g=='ferry':
            if s['active']:d.polygon([(sx+20,sy-46),(sx+45,sy-40),(sx+20,sy-32)],fill=c['handle'],outline=INK)
            x,y=q
            d.ellipse((x-42,y-5,x+42,y+13),fill=(88,117,120) if self.style else (104,111,115))
            if not sprite('boat',q,(0,10)):
                d.polygon([(x-41,y-5),(x-31,y-15),(x+26,y-15),(x+42,y-3),(x+21,y+9),(x-25,y+9)],fill=c['boat'],outline=INK,width=3)
                d.line((x-3,y-5,x-3,y-39),fill=c['dark'],width=4)
                d.polygon([(x-6,y-39),(x-23,y-13),(x-6,y-13)],fill=c['light'],outline=INK)
        if not sprite('player',p):self.person(d,*p,c['player'],f,prev['p']!=s['p'],0<=s['phase']<10 or 0<=s['after_take']<8)
        if g=='cloister':
            x,y=q
            if not sprite('bell',q,(0,4)):
                d.polygon([(x-7,y-6),(x-5,y-12),(x+5,y-12),(x+7,y-6),(x+12,y+3),(x-12,y+3)],fill=c['bell'],outline=INK,width=2)
                d.rectangle((x-2,y-16,x+2,y-12),fill=c['light'])
            if 14<=s['phase']<21:d.ellipse((x-18,y-8,x+18,y+8),outline=c['light'],width=2)
        if g=='garden' and s['reward']:self.flower(d,p[0]+14,p[1]-28,c)
        return im

    @staticmethod
    def flower(d,x,y,c):
        for dx,dy in [(0,-7),(-8,-1),(8,-1),(-5,7),(5,7)]:
            d.ellipse((x+dx-7,y+dy-7,x+dx+7,y+dy+7),fill=c['flower'],outline=rgb(c['flower'],.66))
        d.ellipse((x-4,y-4,x+4,y+4),fill=c['bell'])


def jsonout(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8');temp.replace(path)


def make(root,atlas_path,game,variant,arm):
    data=shot(game,variant,arm);here=root/'cases_v2'/data['id'];here.mkdir(parents=True,exist_ok=True)
    if (here/'control-ready.json').is_file():return here
    sizes={'player':(40,55),'npc':(39,55),'bell':(22,24),'crate':(48,44),'boat':(88,51),'sprout':(27,24)}
    sprites={}
    for key,size in sizes.items():
        with Image.open(atlas_path.parent/'sprites'/f'{key}.png') as original:
            item=original.convert('RGBA');item.thumbnail(size,Image.Resampling.LANCZOS);sprites[key]=item
    with Image.open(atlas_path) as atlas:
        art=Painter(data['layout'],atlas.convert('RGB'),True,sprites)
    gray=Painter(data['layout'],None,False);t=data['frames']
    art.frame(t[0],t[0]).save(here/'first.png')
    ff=os.environ.get('FFMPEG','ffmpeg')
    cmd=[ff,'-nostdin','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate',str(FPS),
         '-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','13','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart',str(here/'structure.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,s in enumerate(t):proc.stdin.write(gray.frame(s,t[max(0,i-1)]).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('Blockout encoding failed')
    jsonout(here/'plan.json',data)
    jsonout(here/'control-ready.json',{'id':data['id'],'frames':NFRAMES,'role':'procedural_geometry_control',
            'first_sha256':hashlib.sha256((here/'first.png').read_bytes()).hexdigest(),
            'structure_sha256':hashlib.sha256((here/'structure.mp4').read_bytes()).hexdigest()})
    return here


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('atlas',type=Path)
    p.add_argument('game',choices=GAMES);p.add_argument('index',type=int);p.add_argument('arm',choices=['a','b','idle'])
    a=p.parse_args();print(make(a.root,a.atlas,a.game,a.index,a.arm))
