import umm_swan
"""Qwen3.5-4B online training and free-selection evaluation, one process per GPU."""
import argparse,os,json,time,math
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from batching import batch_vision
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.distributed as dist
from data import Windows,SEED,PARENT
from extract import load_model
from adaptive import read,objective,counts
from features import prompts
from score import predict,score

class Online(nn.Module):
    def __init__(self,device):
        super().__init__()
        self.net,tok,ports=load_model(device,online=True)
        core=self.net.get_base_model()
        from qconv import causal
        from delta import training_delta
        delta=training_delta
        if os.getenv('USE_FLA','0')=='1':
            try:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule as delta
            except ImportError as exc:
                print('using local delta',exc,flush=True)
        for layer in core.model.language_model.layers:
            if hasattr(layer,'linear_attn'):
                layer.linear_attn.causal_conv1d_fn=causal
                layer.linear_attn.chunk_gated_delta_rule=delta
        print('delta',delta.__module__,flush=True)
        self.prompt=prompts(core,tok,device)
        if os.getenv('BATCH_VISION','1')=='1':
            batch_vision(core.model.visual)
        # Reuse the parent's trainable LoRA and task ports. No mask head, new IDs or selector.
        self.ports=nn.ParameterDict({k[6:].replace('.','_'):nn.Parameter(v.float()) for k,v in ports.items()})
        for p in self.net.parameters():
            if p.requires_grad:p.data=p.data.float()
        ids=[tok.encode(str(i),add_special_tokens=False) for i in range(8)]
        assert all(len(i)==1 for i in ids)
        self.register_buffer('digits',core.model.language_model.embed_tokens.weight[[x[0] for x in ids]].detach())
        assert not core.model.language_model.embed_tokens.weight.requires_grad
        assert len(core.model.language_model.layers)==32
    def forward(self,rgb,sel,first_mask=None):
        n=len(rgb);dev=rgb.device
        base=self.net.get_base_model().model
        lm=base.language_model
        pix=rgb.float().permute(0,3,1,2)/127.5-1
        pix=pix.reshape(n,3,20,2,16,20,2,16).permute(0,2,5,3,6,1,4,7)
        pix=pix.unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).bfloat16()
        grid=torch.tensor([[1,40,40]]*n,device=dev)
        def vision(x):
            return base.visual(x,grid_thw=grid).pooler_output.reshape(n,400,-1)
        v=checkpoint(vision,pix,use_reentrant=False) if self.training else vision(pix)
        ids,pos,vis,slots=zip(*(self.prompt[int(i)] for i in sel[:,0]))
        x=lm.embed_tokens(torch.stack(ids))
        row=torch.arange(n,device=dev)[:,None]
        vi=torch.tensor(vis,device=dev)[:,None]+torch.arange(400,device=dev)
        act=torch.tensor(slots,device=dev)[:,None]+torch.arange(4,device=dev)
        x[row,vi]=v.to(x.dtype)
        if first_mask is not None:
            assert getattr(self,'feedback',False) and not getattr(self,'joint_queries',False)
            from mask_feedback import encode_mask
            mi=act[:,2:3]+1+torch.arange(25,device=dev)
            mv=encode_mask(base.visual,first_mask,self.training)
            x[row,mi]=mv.to(x.dtype)
            act[:,2:]+=27
        a=self.ports.action_weight[torch.as_tensor(sel[:,1:],device=dev).long()]
        x[row,act]=torch.stack([a,self.ports.query.expand_as(a)],dim=2).flatten(1,2).to(x.dtype)
        rot=lm.rotary_emb(x,torch.stack(pos,1))
        query_mask=None
        if getattr(self,'joint_queries',False):
            from joint_queries import query_visibility
            query_mask=query_visibility(act,x.shape[1])
        for layer in lm.layers:
            def block(t,layer=layer):
                mask=query_mask if layer.layer_type=='full_attention' else None
                return layer(t,position_embeddings=rot,attention_mask=mask,use_cache=False)
            x=checkpoint(block,x,use_reentrant=False) if self.training else block(x)
        raw=x[row,torch.cat([vi,act[:,1::2]],1)]
        out=read(raw,lm.norm.weight,self.digits,self.ports.classifier,self.ports.states)
        if getattr(self,'decoder_enabled',False):
            out['decoder']=self.decoder
        if getattr(self,'motion_enabled',False):
            out['motion']=self.motion
            out['actions']=a
        return out

class Bank:
    def __init__(self,name,extras=False):
        self.w=w=Windows(name,extras)
        w.index_images()
        self.labels=w.labels()
        self.rgb=lru_cache(maxsize=9000)(w.rgb)
    def targets(self,ids,device):
        return {k:torch.as_tensor(getattr(self.w,k)[ids],device=device)for k in ['event','state','valid','flags']}
    def warm(self,ids):
        for i in ids:self.rgb(int(i))
    def inputs(self,ids,device):
        return (torch.as_tensor(np.stack([self.rgb(int(i))for i in ids]),device=device),self.w.sel[ids])

def atomic_json(path,d):
    tmp=path.with_suffix('.temp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False))
    tmp.replace(path)

@torch.no_grad()
def test_causal(net,bank,device):
    net.eval()
    rgb,sel=bank.inputs(np.array([0,1]),device)
    changed=sel.copy();changed[:,2]=(changed[:,2]+1)%6
    a=net(rgb,sel);b=net(rgb,changed)
    diff={k:(a[k][:,0]-b[k][:,0]).abs().max().item() for k in ['h','score','ev','state']}
    diff['visual']=(a['visual']-b['visual']).abs().max().item()
    assert max(diff.values())<1e-4,diff
    assert (a['h'][:,1]!=b['h'][:,1]).any()
    return diff

@torch.no_grad()
def evaluate(net,bank,device,folder,step,bs):
    rank=dist.get_rank();world=dist.get_world_size()
    net.eval()
    ids=np.arange(rank,len(bank.w.uid),world)
    records=[]
    for j in range(0,len(ids),bs):
        records.append(predict(net(*bank.inputs(ids[j:j+bs],device))))
    arrays={k:np.concatenate([z[k]for z in records])for k in records[0]}
    np.savez_compressed(folder/f'pred-{step}-{rank}.npz',ids=ids,**arrays)
    dist.barrier()
    if rank==0:
        parts=[np.load(folder/f'pred-{step}-{r}.npz')for r in range(world)]
        ix=np.concatenate([d['ids']for d in parts])
        order=ix.argsort()
        assert np.array_equal(ix[order],np.arange(len(bank.w.uid)))
        allp={k:np.concatenate([z[k]for z in parts])[order]for k in arrays}
        for d in parts:d.close()
        metrics=score(bank.w,ix[order],allp,bank.labels)
        atomic_json(folder/f'diagnostic-{step}.json',metrics)
        print('diagnostic',step,metrics,flush=True)
        umm_swan.log(step, metrics, folder.name)
    dist.barrier()

def train():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--micro',type=int,default=16)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--wait-ready',type=Path,help='Delay all model work until the previous GPU process has released its lock.')
    p.add_argument('--eval-start',action='store_true')
    p.add_argument('--profile-local',action='store_true',
                   help='Benchmark 16, 24 and 32 samples per GPU before training; one update per batch.')
    args=p.parse_args()
    if args.wait_ready:
        print('Imports ready; waiting for handoff',args.wait_ready,flush=True)
        while not args.wait_ready.exists():time.sleep(1)
    rank=int(os.environ['LOCAL_RANK']);device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    dist.init_process_group('nccl')
    world=dist.get_world_size()
    assert args.batch%(world*args.micro)==0
    net=Online(device)
    params={k:p for k,p in net.named_parameters() if p.requires_grad}
    opt=torch.optim.AdamW(params.values(),lr=8e-5,weight_decay=.01,betas=(.9,.95),fused=True)
    umm_swan.start('warehouse-online', dict(architecture='Qwen3.5-4B',steps=args.steps))
    feed=Bank('train',True)
    test=Bank('diagnostic')
    assert not set(feed.w.layout)&set(test.w.layout)
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    start=0
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu',weights_only=True)
        assert params.keys()==saved['model'].keys()
        old=json.loads((args.resume.parent/'config.json').read_text())
        assert old['steps']==args.steps and old['seed']==SEED
        assert args.profile_local or old['batch']==args.batch
        assert old['extra_ids']==feed.w.extra_ids and old['train']==len(feed.w.uid)
        with torch.no_grad():
            for k,v in params.items():v.copy_(saved['model'][k])
        opt.load_state_dict(saved['optimizer']);start=saved['step']
        assert all(int(s['step'])==start for s in opt.state.values())
        print('restored',rank,start,'optimizer tensors',len(opt.state),flush=True)
        del saved
    proof=test_causal(net,feed,device)
    if args.profile_local:
        from tune_batch import profile
        args.micro=profile(net,feed,device,params,lambda rows:atomic_json(folder/'profile.json',rows))
        args.batch=world*args.micro
        print('selected per GPU',args.micro,'global',args.batch,flush=True)
    if rank==0:
        config=dict(parent=str(PARENT),seed=SEED,steps=args.steps,world=world,micro=args.micro,
                    batch=args.batch,train=len(feed.w.uid),double=int(feed.w.double.sum()),
                    params=sum(p.numel()for p in params.values()),added=0,causal=proof,
                    extra_ids=feed.w.extra_ids,resume=str(args.resume),start=start,
                    accumulation=args.batch//(args.micro*world),batch_vision=os.getenv('BATCH_VISION','1')=='1',
                    prefetch=True)
        atomic_json(folder/'config.json',config)
        print('Q4 online',config['params'],'train',config['train'],'causal',proof,flush=True)
    # Flatten gradients once per update. Normalize over all valid targets on all cards.
    if args.eval_start:evaluate(net,test,device,folder,start,min(16,max(8,args.micro)))
    def sample(j):
        return np.random.default_rng(SEED+j).integers(0,len(feed.w.uid),args.batch).reshape(world,-1)[rank]
    pool=ThreadPoolExecutor(max_workers=1)
    pending=pool.submit(feed.warm,sample(start+1))
    rank_stats=[]
    for j in range(start+1,args.steps+1):
        net.train()
        pending.result()
        ix=sample(j)
        if j<args.steps:pending=pool.submit(feed.warm,sample(j+1))
        if j==start+1:clock=time.monotonic();prev=start
        den=counts(feed.targets(ix,device));dist.all_reduce(den)
        total=torch.zeros(4,device=device)
        opt.zero_grad(set_to_none=True)
        for group in np.split(ix,len(ix)//args.micro):
            b=feed.targets(group,device)
            b['gt']=torch.as_tensor(feed.labels[group],device=device)
            parts=objective(net(*feed.inputs(group,device)),b,den)
            parts.sum().backward()
            total+=parts.detach()
        grad=torch.cat([p.grad.flatten() for p in params.values()])
        dist.all_reduce(grad)
        for p,v in zip(params.values(),grad.split([p.numel()for p in params.values()])):
            p.grad.copy_(v.view_as(p))
        del grad
        norm=nn.utils.clip_grad_norm_(params.values(),1,error_if_nonfinite=True)
        opt.param_groups[0]['lr']=8e-5*min(1,j/30)*(.15+.85*(1+math.cos(math.pi*j/args.steps))/2)
        opt.step()
        if j<=start+3 or j%5==0:
            dist.all_reduce(total)
            umm_swan.train(j, total.sum(), opt, norm, reduced=True, batch_global=args.batch)
            peaks=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device)
            dist.all_reduce(peaks,op=dist.ReduceOp.MAX)
            peak,reserved=[round(x/2**20,1)for x in peaks.tolist()]
            elapsed=time.monotonic()-clock
            rank_stats.append(dict(step=j,seconds=elapsed,updates=j-prev,windows_per_second=args.batch*(j-prev)/elapsed,
                                   peak_alloc_MiB=peak,peak_reserved_MiB=reserved))
            if rank==0:
                print(time.ctime(),j,total.tolist(),norm.item(),'peak MiB',peak,'windows/s',round(rank_stats[-1]['windows_per_second'],2),flush=True)
                atomic_json(folder/'speed.json',rank_stats)
            clock=time.monotonic();prev=j
        if j%100==0 or j==args.steps:
            if rank==0:
                tmp=folder/'saving.tmp'
                torch.save(dict(step=j,model={k:v.detach().cpu() for k,v in params.items()},optimizer=opt.state_dict()),tmp)
                tmp.replace(folder/f'step-{j}.pt')
            dist.barrier()
        if j in (100,args.steps):evaluate(net,test,device,folder,j,min(16,max(8,args.micro)))
    pool.shutdown()
    dist.destroy_process_group()

if __name__=='__main__':train()
