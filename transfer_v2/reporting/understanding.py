"""Recount held-out answers including the direct-up and interaction subgroups from the prediction files."""
import json,os,sys,collections,csv,math
from pathlib import Path
import numpy as np
from world import F,D,STATES,classes,A,R,G,around
S,W,T=map(lambda k:Path(os.getenv(k)),('S','GWORK','T'));O=Path(os.environ['OS'])
def load(p):return json.loads(p.read_text())
def rows(path):return list(map(json.loads,open(path)))
def dump(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 f=path.with_suffix('.tmp')
 f.write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False));f.replace(path)
def writecsv(path,data):
 if not data:return
 path.parent.mkdir(parents=True,exist_ok=True)
 with open(path,'w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
  w.writeheader();w.writerows(data)
def count(ok,mask):
 x=ok[mask];n=int(x.size);c=int(x.sum())
 return dict(correct=c,n=n,accuracy=c/n if n else None)
def grouped(ok,pos,mask):
 a=count(ok,mask&pos);b=count(ok,mask&~pos)
 return dict(**count(ok,mask),positive=a['accuracy'],n_pos=a['n'],hit_pos=a['correct'],negative=b['accuracy'],n_neg=b['n'],hit_neg=b['correct'],balanced=(a['accuracy']+b['accuracy'])/2 if min(a['n'],b['n'])else None)
def classbin(g,n):
 return np.array([n in y for y in classes[g]]+[False]*(17-len(classes[g])))
def specific(task,y,p,state,ground,d):
 result=[];groups=np.array([r['group']for r in d]);games=np.array([r['game']for r in d]);pre=ground['pre'];post=ground['post']
 def case(name,ok,mask):result.append(dict(task=task,group=t,case=name,**count(ok,mask)))
 up=A.index('up');get=A.index('interact');pair=6+get*6+up
 jetty=np.array([r['game']==F and r['s'][0]==r['l']['x'] for r in d])
 near=np.array([r['game']==F and around(r['s'][0],r['l']['npc'])<=1 for r in d])
 kb=classbin(F,'key');dp=classbin(F,'depart')
 class1=y[:,get];class2=y[:,pair].clip(0)
 for t in 'ABC':
  ids=(games==F)&(groups==t);dock=(games==D)&(groups==t)
  eligible=ids&jetty
  case('开局向上·应开船',dp[p[:,up]],eligible&dp[y[:,up]])
  case('开局向上·应停靠',~dp[p[:,up]],eligible&~dp[y[:,up]])
  for k in range(4):
   case(['空手','只有钥匙','只有货箱','两件都有'][k]+'·首步向上',p[:,up]==y[:,up],eligible&np.array([r['s'][1]==k for r in d]))
  case('交互获得钥匙·事件召回',kb[p[:,get]],ids&kb[class1])
  case('交互获得钥匙·整组事件',p[:,get]==class1,ids&kb[class1])
  case('交互重复·无新钥匙',~kb[p[:,get]],ids&(pre[:,0]==1))
  case('交互过远·无新钥匙',~kb[p[:,get]],ids&(pre[:,0]==0)&~near)
  case('交互近距离但规则禁止·无新钥匙',~kb[p[:,get]],ids&(pre[:,0]==0)&near&~kb[class1])
  both=(p[:,get]==class1)&(p[:,pair]==class2)
  for v,title in [(True,'开船'),(False,'停靠')]:
   mask=eligible&kb[class1]&(dp[class2]==v)&(y[:,pair]>=0)
   case('拿钥匙再向上·应'+title+'·两步全对',both,mask)
  for key,title in [('gate_open','开门'),('gate_closed','关门'),('lever_down','扳下 A 杆'),('leverB_down','扳下 B 杆')]:
   flag=classbin(D,key)
   case(title+'·单步整组事件',p[:,:6]==y[:,:6],dock[:,None]&flag[y[:,:6]])
  if state is not None:
   for val,label in [(1,'钥匙归玩家'),(0,'钥匙归 NPC')]:
    case('交互后'+label,state[:,get,0]==val,ids&(post[:,get,0]==val))
   j=6+get*6
   target=post[:,j:j+6,0]
   case('拿钥匙后再按一次·两次都持有',(state[:,get,None,0]==1)&(state[:,j:j+6,0]==1),ids[:,None]&kb[class1,None]&(target==1))
   case('未拾取后原持有者仍是 NPC',state[:,j:j+6,0]==0,ids[:,None]&(post[:,get,None,0]==0)&(target==0))
 return result
def read_task(task):
 ck=load(S/task/'done.json')
 curve=[];scores=[];byrule=[];states=[];probes=[]
 for path in sorted((S/task).glob('val-*.json'),key=lambda p:int(p.stem[4:])):
  q=load(path)
  for dataset,groups in q.items():
   for key,m in groups['events'].items():
    curve.append(dict(task=task,step=int(path.stem[4:]),dataset=dataset,group=key[0],game=key[2:-1],steps=int(key[-1]),**m))
 for ds in ('blind','test'):
  pred=dict(np.load(S/task/(ds+'.npz')));p=pred['events'];state=pred.get('states')
  gt=dict(np.load((S if ds=='blind' else O)/'data'/(ds+'.npz')));y=gt['y']
  assert p.shape==y.shape and np.all((p>=0)&(p<17))
  ids=[{}]*len(y) if ds=='test' else rows(W/'blind.jsonl')
  code=np.array([r.get('code','') for r in ids])
  src=np.array([r.get('group','A')for r in ids])
  if ds=='blind':probes+=specific(task,y,p,state,gt,ids)
  for g,game in enumerate(G):
   for group in sorted(set(src)):
    sel=(gt['gi']==g)&(src==group)
    if not sel.any():continue
    assert (p[sel]<len(classes[game])).all()
    for k in (1,2):
     valid=y[:,:6]>=0 if k==1 else y[:,6:]>=0
     ok=p[:,:6]==y[:,:6]
     pos=y[:,:6]>0
     if k==2:
      ok=np.repeat(ok,6,axis=1)&(p[:,6:]==y[:,6:])
      pos=np.repeat(pos,6,axis=1)|(y[:,6:]>0)
     z=dict(task=task,step=ck['selected'],dataset=ds,group=group,game=game,steps=k)
     key=group+'/'+game+str(k)
     m=grouped(ok,pos,valid&sel[:,None]);ref=ck['test'][ds]['events'][key]
     assert m['n']==ref['n'] and m['accuracy']==ref['raw'] and m['balanced']==ref['balanced']
     scores.append(dict(**z,**m))
     if ds=='blind':
      for c in sorted(set(code[sel])):
       ii=code==c
       byrule.append(dict(**z,code=c,level=R[c]['level'],rule=R[c]['rule'],**grouped(ok[ii],pos[ii],valid[ii])))
    if state is not None and ds=='blind':
     before=np.concatenate([np.repeat(gt['pre'][sel,None],6,axis=1),np.repeat(gt['post'][sel,:6],6,axis=1)],axis=1)
     for j,field in enumerate(STATES[game]):
      z=gt['post'][sel,:,j];y0=before[:,:,j];s=state[sel,:,j];m=ck['test'][ds]['states'][group+'/'+game+'/'+field]
      for content,flag in [('all',z>=0),('change',(z>=0)&(z!=y0)),('hold',(z>=0)&(z==y0))]:
       res=grouped(z==s,z==1,flag)
       assert [res['correct'],res['n']]==m[content]
       states.append(dict(task=task,step=ck['selected'],group=group,game=game,field=field,content=content,macro_f1=m['macro_f1'] if content=='all'else None,**res))
 print(task,'selected',ck['selected'],'checked',len(scores),'splits',len(byrule),'rules',len(states),'state measures')
 return [curve,scores,byrule,states,probes]
if __name__=='__main__':
 tasks=[k for k in ('u','q','us','qs') if (S/k/'done.json').is_file()]
 data=[read_task(k)for k in tasks]
 for name,sets in zip(['convergence','scores','rules','states','interaction'],zip(*data)):
  d=sum(sets,[]);f=S/'report'/('under-'+name)
  writecsv(f.with_suffix('.csv'),d)
  if d:dump(f.with_suffix('.json'),d)
