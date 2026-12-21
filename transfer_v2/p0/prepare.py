"""Confirm all training inputs, joint class support and paired evaluation controls before P0."""
from commonp import *
from minibatch import WORLD,LOCAL,TOTAL,select
def stages():
 for name in ['work','frames','references','us','lance.safetensors']:
  link(inputs/name,T/name)
 # Reuse only the common VAE, target arrays and training-only maps, never previous feature tables.
 (T/'gen').mkdir(exist_ok=True)
 for n in ['Wan2.2_VAE.pth','targets.bf16','zmeta.json','zindex.npy','vae.ready','plan.npz','effects.npy','zjobs.npy','latent-status.u8']:
  if n=='Wan2.2_VAE.pth'or not extra:link(inputs/'gen'/n,T/'gen'/n)
 (T/'gen/statics').mkdir(exist_ok=True)
 link(domainroot/'rgb-scratch',T/'rgb')
 assert not (T/'features').exists()and W==T/'work'
 assert (T/'us/best.pt').is_file()
def check():
 stages()
 proot=base/'DESIGN.md'
 write(proot,(code/'DESIGN.md').read_bytes())
 write(DL/proot.name,proot.read_bytes())
 for target in (base,DL):write(target/'INFERENCE.md',(code/'INFERENCE.md').read_bytes())
 meta=dict(domain=domainroot.name,source=pname,code=plan_def(),design=digest(proot),manifest=digest(W/'manifest.jsonl'),templates=digest(W/'templates.npz'))
 upstream=S/'handoff/data'if extra else S/'data'
 assert meta['manifest']==digest(upstream/'manifest.jsonl')
 assert meta['templates']==digest(upstream/'templates.npz')
 full=rows(W/'manifest.jsonl')
 if extra:full=[r for r in full if r['split']=='challenge']
 seen={};prefix={};hist=defaultdict(Counter);splits=Counter();cards=Counter()
 files={}
 for r in full:
  game=r['game'];key=block_key(r);idx=r['uid'];files[idx]=r['image']
  assert r['group']=='A'or r['split']!='train'
  ref=R[r['code']]
  assert ref['rule']==r['rule']and ref['game']==game and ref['group']==r['group']
  st,ev=seq(r['l'],ref,r['s'],[A.index(t)for t in r['actions']])
  assert ev==r['events'] and list(map(list,st))==r['states']
  assert seen.setdefault(key,ev)==ev
  start=(*key[:3],key[3][:2]);assert prefix.setdefault(start,ev[:2])==ev[:2]
  splits[r['split']]+=1
  for j,i in enumerate(to_int(game,ev)):
   hist[r['split']][j%2,i]+=1
   cards[len(ev[j])]+=1
 assert len(full)==len(files)and splits==({'challenge':1728} if extra else {'train':20000,'val':288,'testA':2000,'testB':2000,'testC':2000,'keys':2000})
 def imgcheck(u):
  p=T/'frames'/u/'0.jpg'
  assert digest(p)==files[u],(u,p)
 with ThreadPoolExecutor(8)as pool:list(pool.map(imgcheck,files))
 print('Independent engine replay',pname,dict(splits),'distinct',len(seen),len(prefix),dict(cards),flush=True)
 units=[]
 for part,c in sorted(hist.items()):
  for j in (0,1):
   for i,(g,z)in enumerate(codes):
    units.append(dict(split=part,position=j+1,code=i,game=g,event='+'.join(z)or'none',count=c[j,i]))
 csvsave(data/'support.csv',units)
 meta.update(counts=splits,unique=len(seen),prefix=len(prefix),items=cards,labels=digest(data/'support.csv'))
 if not extra:
  training=[r for r in full if r['split']=='train']
  blocks=[r for r in rows(W/'blocks.jsonl')if r['split']=='train']
  assert len(blocks)==40000
  train=np.full((len(blocks),2),-1,'i2')
  for j,r in enumerate(blocks):
   cl=training[j//2];a=2*(j%2)
   assert r['block']==j%2 and r['clip']==cl['uid']and not r['legacy']
   assert r['game']==cl['game']and r['rule']==cl['rule']
   assert r['events']==cl['events'][a:a+2] and r['actions']==cl['actions'][a:a+2]
   train[j]=to_int(r['game'],r['events'])
  def start(r):assert digest(T/'frames'/r['clip']/'8.jpg')==r['image']
  with ThreadPoolExecutor(8)as pool:list(pool.map(start,blocks[1::2]))
  write(data/'oracle.i16',train.astype('<i2').tobytes())
  ref=read(S/'data/sampler-full.json')
  assert ref['manifest']==meta['manifest'] and ref['input_order']==sha(('\n'.join(r['uid']for r in training)).encode())
  assert len(training)==ref['unique_clips']and WORLD==6 and TOTAL==192 and LOCAL==32
  old=np.empty(0,'i8');fresh=np.arange(len(training))
  ids=np.array([[select(s,fresh,old,rank)for rank in range(6)]for s in range(1,5001)],dtype='<i4')
  assert ids.shape==(5000,6,32)and np.all(np.bincount(ids.reshape(-1))==24)and np.all(ids[:,:,::2]+1==ids[:,:,1::2])
  assert sha(ids.tobytes())==ref['sha256']
  write(data/'sampler.i32',ids.tobytes())
  a=read(original()/'config.json')
  assert a['index_sha256']==ref['sha256']and a['native_kv']and a['view']=='e'and a['frozen_event_positions']==2 and a['frozen_visual_positions']==0
  assert a['understanding_branch']=='us'and a['understanding_step']==500
  assert a['resolution']==640 and a['tokens']['total']==310 and a['global_batch']==TOTAL and a['global_clips']==96
  assert parent()==(Z/'S1/step-010000.pt'if pname=='three'else Z/'three/extra/3e/step-005000.pt')
  vocab={i for _,i in hist['train']}
  atoms={e for i in vocab for e in codes[i][1]}
  assert all(e in atoms for _,z in codes for e in z)
  assert np.all(train>=0)
  missing=sorted(set(range(len(codes)))-vocab)
  meta.update(blocks=digest(W/'blocks.jsonl'),oracle=digest(data/'oracle.i16'),sampler=ref['sha256'],unseen=missing,parent=str(parent()),original=digest(original()/'config.json'))
  print('Original order reproduced. Missing joint classes',missing,'rows',[(t,i,n) for t,x in hist.items()for (j,i),n in x.items()if i in missing],flush=True)
  meta['latents']={f:digest(T/'gen'/f)for f in ('plan.npz','zmeta.json','effects.npy','zindex.npy','targets.bf16')}
 if extra or pname=='real':meta['noise']=digest(W/'noise-aliases.json')
 source=read(S/'us/weights.json')
 assert source['selected']==500
 for n,attr in source['files'].items():assert digest(T/'us'/n)==attr['sha256']
 meta['teacher']=digest(S/'us/weights.json')
 save(data/'checks.json',meta)
 print('All inputs verified',domainroot,digest(data/'checks.json'),flush=True)
if __name__=='__main__':check()
