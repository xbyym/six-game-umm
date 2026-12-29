import umm_swan
from fit_metrics import *
from controls import *
from pathlib import Path
import functools
@functools.lru_cache(4)
def batch_data(tag,split):
 gate(tag)
 return tuple(t.cuda().float()for t in torch.load(R/('lance_'+tag)/(split+'.pt'),map_location='cpu',weights_only=True))
def run_config():
 return float(os.getenv('SIGMA','0.12'))
def initial(static,noise):
 return static+run_config()*noise
@torch.no_grad()
def generate(net,f,c,z0,n):
 z=z0
 for h in range(n,0,-1):
  t=z.new_full((len(z),),h/n)
  z=z-net(f,c,z,t)/n
 return z
def show_stat(stat):
 return ' '.join(f"{k}={stat['scores'][k]['psnr']:.2f}" for k in ('pred','swap','copy','vae')) + ' '+ ' '.join(f"{k}={stat[k]:.3f}"for k in ('mse_recovery','foreground_recovery','control_gain','control_wins'))
def strong(s):
 return (s['mse_recovery']>=.75 and s['foreground_recovery']>=.60 and s['control_gain']>.20 and s['control_wins']>.80 and s['scores']['pred']['psnr']>=25)
@torch.no_grad()
def assess(net,vae,tag,split,loc,j,limit=0,steps=6):
 # One fixed noise draw per unique first frame for paired controls.
 ids=groups[split];nm=3 if split=='train' else 4
 if limit:ids=ids[:limit]
 f,c,anchor,z=batch_data(tag,split)
 rng=torch.Generator(device='cuda').manual_seed(83242)
 noise=torch.randn(len(ids),1,12,20,48,device='cuda',generator=rng).repeat_interleave(nm,0)
 tables={k:[]for k in ['pred','swap','copy','vae']}
 previews=loc/('review_'+split);previews.mkdir(exist_ok=True,parents=True)
 for b in range(0,len(ids),4):
  keys=ids[b:b+4];sl=slice(b*nm,(b+len(keys))*nm)
  first=f[sl];source=initial(anchor[sl],noise[sl])
  rgb,cam=raw(keys,nm);ref=rgb[:,1:]
  mask=masks80(keys,nm)
  # Paired same-noise sampled videos can be re-indexed to measure swapped-control error.
  p=generate(net,first,c[sl],source,steps)
  def decoded(x):return decode(vae,torch.cat([first,x],1))[:,1:].cpu().numpy()
  yy=decoded(p); upper=decoded(z[sl])
  idx=np.arange(len(keys)*nm).reshape(-1,nm)
  swapped=yy[np.roll(idx,1,1).flatten()]
  for name,val in [('pred',yy),('swap',swapped),('copy',np.broadcast_to(rgb[:,:1],ref.shape)),('vae',upper)]:
   tables[name].append(compare(ref,val,mask))
  if b<12 or not limit:
   for i,k in enumerate(keys):
    chunk=slice(i*nm,(i+1)*nm)
    if b<12 or not limit:np.savez(previews/f'{k}.npz',pred=yy[chunk],vae=upper[chunk],step=j)
 table={k:np.concatenate(v)for k,v in tables.items()}
 stat=summarize(table,nm)
 stat.update(dict(step=j,split=split,limit=limit,n_steps=steps,tag=tag))
 name=split+('_quick'if limit else '_full')
 np.savez(loc/f'{name}.npz',keys=np.array(ids),**table)
 with (loc/'metrics.jsonl').open('a')as o:print(json.dumps(stat),file=o)
 umm_swan.log(j, stat, f'Eval/{name}')
 print(name,j,show_stat(stat),time.ctime(),flush=True)
 return stat
