import umm_swan
from bench import *
import io
def batch_stream(ds,bs,step):
 # Matched stream of underlying clips. Three venues selected by random shard order.
 # The second pass swaps original/material; each D2mat clip occurs exactly once.
 size=15
 assert (size*80)%bs==0
 per=size*80//bs
 shas={k:digest(name(k))for k in ['D2','mat']}
 for epoch in range(step*bs//84000,2):
  shards=np.random.default_rng(15011+epoch).permutation(1050)
  for j in range(0,1050,size):
   beg=(epoch*84000+j*80)//bs
   if step>=beg+per:continue
   pool=[];uids=[];sel=[];acts=[];targets=[]
   for si in shards[j:j+size]:
    orig=int(si)*80;paths=[root/'latent'/key/f'{orig:06d}.npz'for key in (['D2','mat']if ds=='D2mat'else ['D2'])]
    while not all(p.exists()for p in paths):
     log('waiting for original cache',paths);time.sleep(10)
    bit=(np.random.default_rng(110302+int(si)).permutation(80)%2)^epoch if ds=='D2mat' else np.zeros(80,dtype=int)
    files=[]
    for path_ in paths:
     with np.load(path_)as z:
      assert z['sha'].item()==shas[path_.parent.name]
      files.append({k:z[k] for k in ['hold','target','acts','obs','uid']})
    if len(files)>1:
     assert all(np.array_equal(files[0][k],files[1][k]) for k in ['obs','acts'])
     assert all(b=='material-'+a for a,b in zip(files[0]['uid'],files[1]['uid']))
    sel.extend((files[0]['obs']+len(pool)*4+4*bit).tolist());pool.extend(v['hold']for v in files)
    acts.append(files[0]['acts'])
    targets.append(np.stack([files[t]['target'][i]for i,t in enumerate(bit)]))
    uids.extend(str(files[t]['uid'][i])for i,t in enumerate(bit))
   h=torch.from_numpy(np.concatenate(pool)).view(BF)
   target=torch.from_numpy(np.concatenate(targets)).view(BF)
   a=torch.from_numpy(np.concatenate(acts));sel=torch.tensor(sel)
   perm=np.random.default_rng(23456+beg).permutation(len(sel)).reshape(-1,bs)
   for off,ii in enumerate(perm):
    if beg+off<step:continue
    yield h[sel[ii]].cuda(),target[ii].cuda(),F.one_hot(a[ii].cuda(),6).to(BF),[uids[u]for u in ii]
def save(obj,p):
 tmp=p.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,p)
def train(ds):
 assert ds in ['D2','D2mat']
 dst=root/ds;dst.mkdir(exist_ok=True)
 seed_=15011;torch.manual_seed(seed_)
 bs=3;limit=168000//bs
 m=Model();vae=None
 sha=[l.split()[0] for l in open(root/'logs/base.sha256')];assert len(sha)==2 and sha[0]==sha[1]
 cfg=dict(**m.info,sha=sha[0],dataset=ds,manifests={k:digest(name(k))for k in (['D2','mat']if ds=='D2mat'else ['D2'])},batch=bs,seed=seed_,limit=limit,loss='uniform residual MSE',schedule='2 shuffled matched passes, 15 shards per buffer')
 opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.01,betas=(.9,.95),fused=True)
 start=0;best=-1
 if (dst/'last.pt').exists():
  state=torch.load(dst/'last.pt',map_location='cpu',weights_only=True)
  assert state['cfg']==cfg
  start=state['step'];best=state['best']
  with torch.no_grad():
   for n,p in m.named_parameters():p.copy_(state['adapter'][n])
  opt.load_state_dict(state['opt']);torch.cuda.set_rng_state(state['rng']);del state
 dump(dst/'config.json',cfg)
 umm_swan.start('Lance-motion20-'+ds, dict(architecture='Lance LoRA',dataset=ds,batch=bs,seed=seed_,steps=limit,start=start,peak_lr=.0001,loss=cfg['loss'],lora_rank=cfg['rank'],lora_alpha=cfg['alpha'],trainable=cfg['trainable']))
 log('start',ds,start,limit,bs,cfg['manifests'])
 st=time.time();lvals=[];batchids=[]
 for k,(h,y,a,ids) in enumerate(batch_stream(ds,bs,start),start+1):
  lr=.0001*min(1,k/60)*(.25+.75*.5*(1+math.cos(math.pi*k/limit)))
  opt.param_groups[0]['lr']=lr
  target=y.float()-h[:,1:].float()
  t=.15+.85*torch.rand(bs,device='cuda');t=torch.where(t>.82,1.,t)
  x=torch.lerp(target,.1*torch.randn_like(target),t[:,None,None,None,None])
  pred=m(a,h,x,t)
  loss=F.mse_loss(pred,target)
  loss.backward()
  gn=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step();opt.zero_grad(set_to_none=True)
  lvals.append(torch.stack([loss.detach(),gn,target.square().mean()]));batchids.append([k,ids])
  if k%10==0 or k<=start+3:
   v=torch.stack(lvals).mean(0).tolist();lvals=[]
   log(ds,k,'loss grad static',v,'lr',round(lr,8),'GB',round(torch.cuda.max_memory_allocated()/1e9,2),'elapsed',round(time.time()-st,1))
   umm_swan.train(k, v[0], opt, v[1], static=v[2], examples=k*bs)
   with open(dst/'loss.jsonl','a')as f:f.write(json.dumps(dict(step=k,loss=v[0],grad=v[1],static=v[2],wall=time.time(),batchids=batchids))+'\n')
   batchids=[]
  if k%100==0:
   torch.cuda.empty_cache()
   rng=torch.cuda.get_rng_state()
   if vae is None:vae=codec()
   full=k in (1000,2000,4600,5000,28000,limit) or k%5000==0
   metrics=bench(m,vae,dst,k,full)
   torch.cuda.set_rng_state(rng)
   score=float(np.mean([metrics[tst][g][0]/max(1,metrics[tst][g][1])for tst in ('T1','T2')for g in 'WPBJ']))
   improved=full and score>best
   if improved:best=score
   umm_swan.log(k, dict(score=score, **{t+'_'+g:values[0]/max(1,values[1]) for t in ('T1','T2') for g,values in metrics[t].items() if g in ('W','P','B','J','both')}), 'Dev/full' if full else 'Dev/probe')
   ckpt=dict(step=k,adapter={n:p.detach()for n,p in m.named_parameters()},cfg=cfg,best=best)
   if improved:save(ckpt,dst/'best.pt')
   if full or k in (100,200,500):save(ckpt,dst/f'adapter-{k:05d}.pt')
   save(dict(**ckpt,opt=opt.state_dict(),rng=rng),dst/'last.pt')
   dump(dst/'status.json',dict(step=k,dev=score,best=best,full=full,examples=k*bs))
   torch.cuda.empty_cache()
 log('done',k)
if __name__=='__main__':train(sys.argv[1])
