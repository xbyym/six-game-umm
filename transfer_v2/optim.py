from full import *
class Shard:
 # Reduce-scatter BF16 grads and update one shard of the FP32 master weights on each GPU.
 def __init__(self,model,rank):
  self.rank=rank
  self.world=dist.get_world_size()
  groups=[('vision',list(model.vision.parameters()),5e-6),('layers',list(model.layers.parameters())+list(model.norm.parameters()),1.5e-5),('embeddings',[model.words.weight,model.event],2e-5),('head',list(model.aux.parameters()),.0003)]
  self.shards=[];self.counts={};self.params=[];config=[]
  for name,ps,lr in groups:
   assert all(p.requires_grad and p.dtype==BF for p in ps)
   n=sum(p.numel() for p in ps)
   self.counts[name]=n
   flat=torch.zeros(n+(-n)%self.world,device='cuda',dtype=BF)
   # initial weights are identical after seeding. Broadcast to guard against nondeterminism.
   i=0
   for p in ps:
    dest=flat[i:i+p.numel()].view_as(p);dest.copy_(p.detach());p.data=dest;i+=p.numel()
   dist.broadcast(flat,0)
   master=nn.Parameter(flat.chunk(self.world)[rank].float())
   self.params.append(master);self.shards.append((flat,ps,master))
   config.append(dict(params=[master],lr=lr,peak=lr,weight_decay=.01 if name!='embeddings' else 0.))
  assert sum(self.counts.values())==sum(p.numel() for p in model.parameters())
  self.opt=torch.optim.AdamW(config,betas=(.9,.95),eps=1e-8,fused=True)
  self.rates=[g['lr'] for g in config]
 @torch.no_grad()
 def step(self,scale,accum=1):
  # Use fixed-size buckets to bound temporary storage.
  for flat,ps,master in self.shards:
   buf=torch.empty_like(master,dtype=BF)
   # reduce across corresponding slices of the distributed parameter
   grads=torch.empty_like(flat);off=0
   for p in ps:
    assert p.grad is not None
    grads[off:off+p.numel()].view_as(p).copy_(p.grad);p.grad=None;off+=p.numel()
   if off<len(grads):grads[off:].zero_()
   dist.reduce_scatter_tensor(buf,grads)
   del grads
   master.grad=buf.float().mul_(1./self.world/accum)
   del buf
  norms=torch._foreach_norm([p.grad for p in self.params])
  gn=torch.stack(norms).square()
  dist.all_reduce(gn)
  total=gn.sum().sqrt()
  torch._foreach_mul_([p.grad for p in self.params],(1/(total+1e-6)).clamp(max=1))
  for group in self.opt.param_groups:group['lr']=group['peak']*scale
  self.opt.step();self.opt.zero_grad(set_to_none=True)
  for flat,ps,master in self.shards:
   dist.all_gather_into_tensor(flat,master.bfloat16())
  return total,gn.sqrt()
