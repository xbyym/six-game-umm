"""One frozen pass over training blocks. Rank output contains event IDs, no teacher vectors or scores."""
from commonp import *
from conditioning import restore_source,prompt,features
from encode import getframe
from latents import training
from videoio import sha as imsha
from flash_attn.ops.triton.layer_norm import rms_norm_fn,_layer_norm_fwd_1pass_kernel as kernel
from datetime import timedelta
import torch,torch.distributed as dist

class Fixed:
 # Match generation/standard_eval.py also in the ordinary 3D domain.
 def __init__(self):
  assert not torch.is_grad_enabled()
  self.policy={128:1,2048:4,1280:4}
  for n in self.policy:
   x=torch.ones((64,n),device='cuda',dtype=torch.bfloat16)
   rms_norm_fn(x,x[0],None,eps=1.e-6)
  self.original=kernel.cache.copy()
  conf={q.num_warps:q for q in kernel.configs}
  for key in self.original:kernel.cache[key]=conf[self.policy[int(key[0])]]
  self.verify()
 def verify(self):
  assert {int(k[0])for k in kernel.cache}==set(self.policy)
  assert all(c.num_warps==self.policy[int(k[0])]for k,c in kernel.cache.items())
  return dict(rms_forward_warps=self.policy)
 def restore(self):
  self.verify();kernel.cache.clear();kernel.cache.update(self.original)

@torch.no_grad()
def infer(teacher,pub,rgb,verify=False):
 assert not teacher.training
 assert all(set(v)=={'game','rule','actions'}for v in pub)
 assert rgb.dtype==torch.uint8 and rgb.shape==(len(pub),640,640,3)
 spec=prompt(pub)
 rule,u,v=spec.T
 indices=torch.stack((u,6+u*6+v),1)
 logits=teacher(rgb,rule)
 pred=logits[torch.arange(len(pub),device='cuda')[:,None],indices]
 assert torch.isfinite(pred).all()
 if verify:
  # The original I route computes both heads, plus a native K/V tap. Compare event logits only.
  auxiliary=[]
  _,same=features(teacher,spec,rgb,verify=True,readout=auxiliary)
  assert torch.equal(pred,same) and len(auxiliary)==len(pub)
 vals=[[classes[q['game']][z]for z in both]for q,both in zip(pub,pred.argmax(-1).tolist(),strict=True)]
 ids=[to_int(p['game'],v)for p,v in zip(pub,vals,strict=True)]
 return ids,vals
def freeze_id(r):
 return {k:r[k]for k in ('game','rule','actions')}
@torch.no_grad()
def main():
 assert not extra and not (T/'features').exists()
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(2)
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=50))
 assert dist.get_world_size()==6
 plan=read(data/'checks.json')
 assert plan['blocks']==digest(W/'blocks.jsonl')and plan['teacher']==digest(S/'us/weights.json')
 net=restore_source()
 assert not any(w.requires_grad for w in net.parameters())
 trace=Fixed()
 blocks=training();assert len(blocks)==40000
 ids=np.arange(rank,len(blocks),6);batch=24
 results=[]
 def load(ix):
  r=blocks[ix]
  return getframe(dict(clip=r['clip'],block=r['block']),0)
 start=time.monotonic()
 with ThreadPoolExecutor(6)as pool:
  for h in range(0,len(ids),batch):
   ix=ids[h:h+batch]
   x=np.stack(list(pool.map(load,ix)))
   pub=[freeze_id(blocks[j])for j in ix]
   y,events=infer(net,pub,torch.from_numpy(x).cuda(),verify=(h in (0,120*batch)))
   for i,raw,u in zip(ix,x,y,strict=True):
    results.append([int(i),*u,imsha(raw)])
   if rank==0 and (h==0 or h%(batch*100)==0):print('Frozen UMM training outputs',pname,h,len(ids),round(time.monotonic()-start,2),flush=True)
 trace.restore()
 tmp=T/'training'
 write(tmp/f'predict-{rank}.json',compact(results),True)
 dist.barrier()
 if rank==0:
  views=sorted(v for r in range(6)for v in read(tmp/f'predict-{r}.json'))
  assert [q[0]for q in views]==list(range(len(blocks)))
  found={};images={};mapping=[]
  pred=np.array([q[1:3]for q in views],'<i2')
  for (j,m,n,h),row in zip(views,blocks,strict=True):
   assert codes[m][0]==codes[n][0]==row['game']
   assert found.setdefault(block_key(row),(m,n))==(m,n)
   assert images.setdefault(row['image'],h)==h
   mapping.append([row['uid'],h,m,n])
  assert len(found)==39821
  write(data/'pred.i16',pred.tobytes())
  write(data/'prediction-trace.jsonl',b''.join(compact(q)+b'\n'for q in mapping))
  assert plan['oracle']==digest(data/'oracle.i16')
  actual=np.fromfile(data/'oracle.i16','<i2').reshape(40000,2)
  info=dict(domain=pname,blocks=len(blocks),prompts=len(found),frames=len(images),pred=digest(data/'pred.i16'),
   teacher=plan['teacher'],matches=int((pred==actual).all(1).sum()),trace=digest(data/'prediction-trace.jsonl'),policy=trace.policy,implementation=digest(Path(__file__)))
  save(data/'predicted.json',info)
  print('Training event IDs checked',info,flush=True)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
