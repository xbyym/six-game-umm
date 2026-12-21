"""Lossless-source comparisons. No temporal interpolation. Captions are outside both viewports."""
from videoio import *
from world import V
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
import subprocess,shutil,sys
D=Path(os.environ['DL']);W=Path(os.environ['GWORK']);T=Path(os.environ['T'])
S=Path(os.environ['S'])
FF=os.getenv('UMM_FFMPEG','ffmpeg')
font=os.environ['UMM_REVIEW_FONT']
@lru_cache(None)
def face(size):return ImageFont.truetype(str(font),size)
ink='#101923';white='#f1f7f7';mute='#a3bac8';teal='#6ae5c2';gold='#ffd688';panel='#1b2a38'
def line(d,xy,s,width,size=24,c=white,center=False):
 while face(size).getlength(s)>width:size-=1
 assert size>=10,s
 d.text(xy,s,fill=c,font=face(size),anchor='mm'if center else 'lm')
def video(path,frames):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.tmp.mp4')
 count=0;pipe=None
 for im in frames:
  if pipe is None:
   w,h=im.size
   pipe=subprocess.Popen([str(FF),'-hide_banner','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','4','-i','-','-an','-vf','fps=24','-c:v','libx264','-threads','5','-pix_fmt','yuv420p','-preset','fast','-crf','12','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
  assert im.size==(w,h)
  pipe.stdin.write(im.tobytes());count+=1
 pipe.stdin.close();assert pipe.wait()==0
 txt=subprocess.check_output([str(FF),'-v','error','-xerror','-threads','3','-i',str(tmp),'-progress','pipe:1','-f','null','-'],text=True)
 assert int([z.split('=')[1]for z in txt.splitlines()if z.startswith('frame=')][-1])==count*6
 tmp.replace(path)
 print(path,w,h,count/4,flush=True)
three=os.getenv('WORLD3D')=='1'
def viewport(im):return im if three else im.crop((0,139,640,501))
def view0(r,i):
 with Image.open((Path(os.environ['OT']) if r.get('legacy') else T)/'frames'/r['uid']/f'{i}.jpg')as a:return viewport(a.convert('RGB'))
def stages(d,r,k,y,w=1300,x=32):
 for i,a in enumerate(r['actions']):
  left=x+i*(w//4);active=i==(k-1)//4
  d.rounded_rectangle((left,y,left+w//4-10,y+44),8,fill=teal if active else panel)
  line(d,(left+16,y+21),f'{i+1}    '+V['actions'][a],w//4-42,22,ink if active else mute)
def demo():
 offset=278 if three else 0
 v={r['uid']:r for r in map(json.loads,open(W/'val.jsonl'))}
 for i,uid in enumerate(['val-dock-B-000000','val-ferry_npc-B-000200']):
  a,b=v[uid],v[uid[:-1]+'1'];assert a['image']==b['image']and a['actions']==b['actions']
  for k in [0]*4+list(range(1,17)):
   im=Image.new('RGB',(1360,688+offset),ink);d=ImageDraw.Draw(im)
   line(d,(32,40),V['games'][a['game']]+'    /    同一画面与动作，切换开'+('门'if i==0 else '船')+'条件',1030,31)
   line(d,(1070,40),'引擎参考    ·    B 组验证',270,21,teal)
   for j,(r,x)in enumerate([(a,32),(b,688)]):
    c=[teal,gold][j]
    line(d,(x,98),'规则 '+str(j+1)+'    '+r['rule'].split(' = ')[-1],640,25,c)
    im.paste(view0(r,k),(x,130))
   stages(d,a,k,514+offset)
   line(d,(32,602+offset),'首帧' if not k else f'第 {(k+3)//4} 步    {k/4:.2f} 秒',250,24,white)
   line(d,(312,602+offset),['同样拉下 A 杆，只有左侧允许开门。','两边都先拿到钥匙，随后只有左侧允许开船。'][i],1000,25,white)
   line(d,(32,651+offset),'画面来自规则引擎。每段含 1 秒首帧展示和 4 秒动作。高亮处为当前按键。',1296,20,mute)
   if k==8:im.save(D/f'engine{3 if three else ""}-{i}.png')
   yield im
if __name__=='__main__':
 path=D/('rules-3d-reference.mp4' if three else 'rules-reference.mp4')
 video(path,demo());(S/'videos').mkdir(exist_ok=True);shutil.copy2(path,S/'videos')
