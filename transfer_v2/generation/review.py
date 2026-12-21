"""Matched sample review. Preserve each generated pixel inside the active 2D viewport, or all 640×640 for 3D."""
from demo import *
from world import F as river,D as dock
import json,sys
from PIL import ImageOps
labels=dict(F0='纯生成',G0='纯生成',O1='原 UMM',O2='原 UMM',O3='原 27B',F1='新 UMM',F2='新 UMM',F3='新 27B',FS1='状态 UMM',FS2='状态 UMM',FS3='状态 27B',G1='UMM 原生',G2='UMM 投影',G3='27B 投影',S1='UMM 原生',S2='UMM 投影',S3='27B 投影',vae='VAE 重建',tiny0='纯生成',tiny1='UMM 原生 EV',pixel='PixelUMM',pixel_tiny='PixelUMM 小样本')
labels.update({'pixel_hold':'首帧起点','pixel_hold_tiny':'首帧起点','3pure':'纯生成','3ev':'UMM 原生 EV','pixel35':'PixelUMM 35 次','pixel35_tiny':'PixelUMM 35 次'})
labels.update({'3e':'UMM 原生 E','3qev':'27B 投影 EV','3qe':'27B 投影 E','3pev':'UMM 投影 EV','3pe':'UMM 投影 E','tinyE':'UMM 原生 E','tinyQ':'27B 投影 EV','tinyQE':'27B 投影 E','tinyP':'UMM 投影 EV','tinyPE':'UMM 投影 E'})
mode_names=dict(noe='屏蔽事件',nov='屏蔽视觉',swape='交换事件',swapv='交换视觉')
def label(t):
 if t=='engine':return ('引擎','目标画面')
 if t.split('@')[0]=='vae':return ('VAE','真值重建')
 if '@'in t:
  x,step=t.split('@')
  return (labels[x],f"{int(step):,} 步")
 tag,_,mode=t.partition('.')
 if tag in ('pixel_hold','pixel_hold_tiny')and not mode:return ('PixelUMM',f'{level(tag):,} 步 · 首帧起点')
 if tag in ('pixel_tiny','pixel','pixel35_tiny','pixel35')and not mode:return ('PixelUMM',f"{level(tag):,} 步 · "+('35 次' if '35'in tag else '4 次'))
 if tag in ('F0','G0','3pure','3ev','tiny0','tiny1','3e','3qev','3qe','3pev','3pe','tinyE','tinyQ','tinyQE','tinyP','tinyPE')and not mode:return (labels[tag],f'{level(tag):,} 步')
 return (labels[tag],mode_names.get(mode,'状态监督'if tag.startswith(('S','FS'))else '事件监督'if tag.startswith(('G','F'))and tag[-1]!='0' else tag))
def rows(sp):
 return list(map(json.loads,open(W/(sp+'.jsonl'))))
def select_pairs(sets='ABC'):
 if sets=='tiny':
  assert three
  chosen=['train-dock-A-00002','train-ferry_npc-A-00001','train-ferry_npc-A-00008']
  trials=choose(list(map(json.loads,open(W/'manifest.jsonl'))),'tiny')
  assert len(trials)==100
  view=[]
  for k,t in zip(chosen,['lever_down','key','parcel'],strict=True):
   a,b=[r for r in trials if r.get('pair')==k]
   assert a['split']==b['split']=='train' and a['image']==b['image'] and a['actions']==b['actions']
   assert t in a['events'][0] and t in b['events'][0]
   if t=='lever_down':assert ('gate_open'in a['events'][0])!=('gate_open'in b['events'][0])
   else:assert ('depart'in a['events'][1])!=('depart'in b['events'][1])
   view.append((dict(a,split='tiny'),dict(b,split='tiny')))
  return view
 out=[]
 for group in sets:
  r=rows('test'+group)
  for g in [dock,river]:
   def eligible(a,b):
    if a['game']!=g:return False
    if 'interact'not in a['actions']:return False
    triggers=a['events']+b['events']
    if g==dock:return any('gate_open'in v for v in triggers)
    return 'key'in a['events'][0] and any('depart'in v for v in triggers)
   a,b=next((a,b)for a,b in zip(r[::2],r[1::2])if eligible(a,b))
   assert a['image']==b['image']and a['pair']==b['pair'] and a['actions']==b['actions']
   out.append((a,b))
 return out
def select_keys():
 r=rows('keys');res=[]
 def find(cond):
  res.append(next(x for x in r if cond(x)and x not in res))
 find(lambda x:x['events'][0]==['key'] and not x['states'][3][-1] and x['s'][0]!=x['states'][3][0])
 find(lambda x:'parcel'in x['events'][0]and 'key'in x['events'][0])
 find(lambda x:x['kind']=='far')
 find(lambda x:x['kind']=='repeated')
 return res
def fixed():
 items=select_pairs();d=dict(pairs=[[x['uid'] for x in pair]for pair in items],keys=[x['uid']for x in select_keys()],selection='First interaction with gate_open on either side. First key event then depart on at least one side. Keys include post-pickup movement, more than one item, out of range, and already held.')
 dest=S/'data/review_ids.json'
 if dest.exists():assert json.loads(dest.read_text())==d
 else:dest.write_text(json.dumps(d,ensure_ascii=False,indent=1))
 print(d)
def level(tag):
 override=os.getenv('REVIEW_STEP')
 if override:return int(override)
 if tag=='vae':return 0
 if tag.startswith('tiny')or tag in ('pixel_tiny','pixel35_tiny','pixel_hold_tiny'):return 500
 return 10000 if tag[0]in ('G','S')else 5000
def predicted(r,t):
 if t=='engine':return [view0(r,k)for k in range(17)]
 if '@'in t:
  tag,step=t.split('@');mode=''
  ph='check' if tag[0]in ('F','O')else 'fast'
  if tag=='vae':ph='val'
 else:
  tag,_,mode=t.partition('.');step=level(tag)
  ph='ablate' if mode else ('tiny' if tag.startswith('tiny')or tag in ('pixel_tiny','pixel35_tiny','pixel_hold_tiny') else r['split'])
 path=T/'rgb'/tag/(ph+'-'+str(step).zfill(6)+('-'+mode if mode else ''))/(r['uid']+'.zst')
 rgb,m=read(path)
 assert m['uid']==r['uid']and m['mode']==(mode or 'base')
 return [view0(r,0)]+[viewport(Image.fromarray(x))for x in rgb]
def draw_title(d,k,r,subtitle,ww):
 line(d,(32,32),subtitle,ww-470,27)
 line(d,(ww-400,32),r['uid']+'   ·   '+('首帧'if not k else f'{k/4:.2f} 秒'),376,18,mute)
 stages(d,r,k,68,w=ww-54,x=32)
def pair_frames(pairs,experiments):
 v=['engine',*experiments]
 h=640 if three else 362
 left=176;ww=left+1328;hh=218+(h+10)*len(v)+48
 for a,b in pairs:
  assert a['image']==b['image']and a['rule']!=b['rule']and a['actions']==b['actions']
  arr=[[predicted(r,tag)for r in [a,b]]for tag in v]
  for k in [0]*4+list(range(1,17)):
   im=Image.new('RGB',(ww,hh),ink);d=ImageDraw.Draw(im)
   text=('三维' if three else '二维')+'  /  '+V['games'][a['game']]+'    ·    '+a['group']+' 组    同画面、同动作，切换规则'
   if a['split']=='tiny':text='三维  /  100 条训练视频拟合检查    ·    '+V['games'][a['game']]+'   500 步'
   draw_title(d,k,a,text,ww)
   for j,r in enumerate([a,b]):
    x=left+j*656
    line(d,(x,144),'规则 '+str(j+1)+'    '+r['code'],640,19,[teal,gold][j])
    line(d,(x,182),r['rule'].replace('\n','   '),640,23)
   for i,(tag,row)in enumerate(zip(v,arr)):
    y=208+(h+10)*i
    title,kind=label(tag)
    line(d,(22,y+h/2-24),title,146,24,teal if not i else white)
    line(d,(22,y+h/2+12),kind,146,19,mute)
    if i:line(d,(22,y+h/2+46),tag,146,18,gold)
    for j,c in enumerate(row):im.paste(c[k],(left+j*656,int(y)))
   line(d,(left,hh-31),'VAE 组独立重建两段引擎画面，其余生成模型分别读取各自上一段的生成末帧。' if any(t.startswith('vae')for t in experiments)else '每段先显示 1 秒起始画面，随后按 4 帧/秒播放 4 秒。第二段动作从各模型自己生成的画面继续。',1300,20,mute)
   yield im
def key_frames(cases,experiments):
 v=['engine',*experiments]
 cols=2;h=640 if three else 362;ww=1360;hh=190+(h+56)*((len(v)+1)//2)+32
 for r in cases:
  arr=[predicted(r,t)for t in v]
  for k in [0]*4+list(range(1,17)):
   im=Image.new('RGB',(ww,hh),ink);d=ImageDraw.Draw(im)
   txt={'pickup':'交互拿到钥匙','far':'离得过远，钥匙留在 NPC 手上','repeated':'已经持有钥匙，再次交互'}.get(r['kind'],'')
   draw_title(d,k,r,('三维' if three else '二维')+'  /  河岸摆渡    ·    '+txt,ww)
   line(d,(32,148),r['rule'].replace('\n','    '),1296,20,gold)
   for i,(t,a)in enumerate(zip(v,arr)):
    x=32+i%2*656;y=178+i//2*(h+56)
    title,kind=label(t)
    line(d,(x,y+18),title+'    /    '+kind+('    ·    '+t if i else ''),635,23,white if i else teal)
    im.paste(a[k],(x,y+46))
   if len(v)%2:
    x=688;y=178+len(v)//2*(h+56)
    line(d,(x,y+18),'起始画面    /    固定在第一次交互前',635,23,gold)
    im.paste(arr[0][0],(x,y+46))
   line(d,(32,hh-26),'对照两人的手部变化和后续动作中的钥匙归属。每个视窗保留原始像素尺寸。',1296,19,mute)
   yield im
def validation_pairs():
 index={r['uid']:r for r in rows('val')}
 result=[]
 for game in [dock,river]:
  r=[index['val-'+game+'-B-'+str(i).zfill(6)]for i in [0,1]]
  assert r[0]['pair']==r[1]['pair']and r[0]['events']!=r[1]['events']
  result.append(tuple(r))
 return result
def validation_movie(tag,step):
 out=S/'videos'/'by-step'/tag/f'{step:06}.mp4'
 if out.exists():return
 video(out,pair_frames(validation_pairs(),[tag+'@'+str(step)]))
 download=D/'by-step'/tag/out.name
 download.parent.mkdir(exist_ok=True,parents=True)
 shutil.copy2(out,download)
def build(name,kind,models):
 fixed()
 if kind=='keys':frames=key_frames(select_keys(),models)
 elif kind=='curve':frames=pair_frames(validation_pairs(),models)
 else:
  pairs=select_pairs(kind)
  frames=pair_frames(pairs,models)
 dest=D/(name+'.mp4')
 video(dest,frames)
 (S/'videos').mkdir(exist_ok=True);shutil.copy2(dest,S/'videos')
if __name__=='__main__':
 if len(sys.argv)==1:fixed()
 else:build(sys.argv[1],sys.argv[2],sys.argv[3:])
