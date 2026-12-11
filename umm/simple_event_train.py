"""Six-GPU continuation with packed real batches, weighted flow and semantic supervision."""
import argparse
import json
import os
import random
import time
from datetime import timedelta
from pathlib import Path
from types import MethodType

import cv2
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

import joint
from native_features import store
from simple_event_data import PARENT, RUN, Recordings
from test_video_review import Qwen2_5_VLVisionFlashAttention2, rms_forward


class EventModel(joint.NativeJoint):
    def __init__(self, parent, labels, device):
        nn.Module.__init__(self)
        self.labels=labels
        self.rune=labels[1].index('纹章')
        self.player=labels[1].index('人物脚点')
        self.event_prior=5.
        self.places=[device.index]*36
        self.base=base=joint.mg.Joint(restore=True)
        base.bits=base.lm_head=nn.Identity()
        layers=base.layers
        base.layers=nn.ModuleList()
        io=torch.load(parent/'io-vision-readouts.pt',weights_only=True,map_location='cpu',mmap=True)
        base.load_state_dict({k[5:]:v for k,v in io.items() if k.startswith('base.')},assign=True)
        for block in base.vision.blocks:
            block.attn.forward=MethodType(Qwen2_5_VLVisionFlashAttention2.forward,block.attn)
        base.to(device)
        # Keep the pretrained vocabulary lookup fixed. All attention, FFNs, path and heads train.
        base.words.requires_grad_(False)
        for i,layer in enumerate(layers):
            state=torch.load(parent/f'layer-{i:02d}.pt',weights_only=True,map_location='cpu',mmap=True)
            layer.load_state_dict(state,assign=True)
            base.layers.append(layer.to(device))
        last=base.layers[-1]
        with torch.device('meta'):
            native=dict(mlp=last.mlp.state_dict(),scale=last.post_attention_layernorm.weight,outscale=base.unnorm.weight)
            self.aux=joint.Grounded(native,*map(len,labels))
        for k in ('scale','outscale','up_proj','gate_proj','down_proj'):
            delattr(self.aux,k)
        self.aux.load_state_dict({k[4:]:v for k,v in io.items() if k.startswith('aux.')},assign=True)
        self.aux.to(device)
        for unit in base.modules():
            if type(unit).__name__=='Qwen2RMSNorm':
                unit.forward=MethodType(rms_forward,unit)
        self.checkpoint_every=1

    def text(self,s):
        ids=self.base.tokenizer.encode(s,add_special_tokens=False).ids
        return self.base.words(torch.tensor(ids,device=self.base.words.weight.device))

    def forward(self,rows,items,noise,times):
        prepared=[self.prepare_tokens(im,r['input']['actions'],r['input']['rule'],joint.phrases(r['input']),h,x,t)
                  for r,(im,h,_),x,t in zip(rows,items,noise,times)]
        return self.forward_prepared(prepared,noise)

    def forward_prepared(self,prepared,noise):
        xs,bounds,masks,positions,und,gen,visual=zip(*prepared)
        lengths=[len(x) for x in xs]
        offsets=[sum(lengths[:i]) for i in range(len(xs))]
        indices=lambda items:torch.cat([x+off for x,off in zip(items,offsets)])
        uu,gg=indices(und),indices(gen)
        rope=tuple(torch.cat(seq) for seq in zip(*positions))
        masks=joint.mg.MaskList(list(masks))
        x=torch.cat(xs)
        for i,layer in enumerate(self.base.layers):
            def run(h,layer=layer):
                return layer(h,lengths,masks,rope,uu,gg,mode_forward='validation')
            x=checkpoint(run,x,use_reentrant=False) if self.training and (i%self.checkpoint_every==0) else run(x)
        result=[]
        for h,b,v,noisy in zip(x.split(lengths),bounds,visual,noise):
            ev=self.base.unnorm(h[[b[3],b[5]]])[None]
            evidence=self.aux.from_hidden(ev,v[None],self.rune)
            velocity=self.base.llm2vae(self.base.gennorm(h[b[9]:])).reshape_as(noisy).float()
            result.append((velocity,evidence))
        return result


def train_loss(net,rows,items,labels,*,histories=None):
    noise=[];targets=[];timepoints=[]
    for im,h,z in items:
        t=torch.empty((),device=z.device).uniform_(0.05,1.)
        start=h[1:].float()+.3*torch.randn_like(z,dtype=torch.float32)
        noise.append((1-t)*z.float()+t*start)
        targets.append(start-z.float());timepoints.append(t)
    with torch.autocast('cuda',torch.bfloat16):
        preds=net(rows,items,noise,timepoints) if histories is None else net(rows,items,noise,timepoints,histories)
        flow=[];sem=[]
        for r,item,(vel,evidence),target in zip(rows,items,preds,targets):
            _,hold,z=item
            # One common weight map for every changing region, including the actor.
            w=1+5*((z.float()-hold[1:].float()).abs().mean(-1)/.25).clamp(0,1)
            flow.append(((vel-target).square().mean(-1)*w).sum()/w.sum())
            sem.append(joint.loss_fn(evidence,joint.truth(r,labels)))
        return torch.stack(flow).mean(),torch.stack(sem).mean()


def synchronize_gradients(parameters,world):
    # Reduce one bounded buffer at a time, leaving room for larger physical batches.
    active=torch.tensor([p.grad is not None for p in parameters],device=parameters[0].device,dtype=torch.int)
    dist.all_reduce(active,op=dist.ReduceOp.MAX)
    group=[];count=0
    def flush():
        grads=[p.grad if p.grad is not None else torch.zeros_like(p) for p in group]
        buf=torch.cat([g.detach().flatten().bfloat16() for g in grads])
        dist.all_reduce(buf)
        buf.div_(world)
        offset=0
        for p,g in zip(group,grads):
            g.copy_(buf[offset:offset+p.numel()].view_as(p))
            p.grad=g
            offset+=p.numel()
    for p,use in zip(parameters,active.tolist()):
        if use:
            group.append(p);count+=p.numel()
            if count>=32*1024*1024:
                flush();group=[];count=0
    if group:flush()


def save(net,opt,step,*,local_root=RUN.parent/'weights'/'native',output_root=RUN):
    # Save large tensors on local storage and publish the complete directory in one operation.
    public=output_root/'checkpoints'/f'step-{step:06d}'
    public.parent.mkdir(parents=True,exist_ok=True)
    path=local_root/public.name
    path.mkdir(parents=True,exist_ok=True)
    for i,layer in enumerate(net.base.layers):
        store({k:v.detach().cpu() for k,v in layer.state_dict().items()},path/f'layer-{i:02d}.pt')
    store({k:v.detach().cpu() for k,v in net.state_dict().items() if not k.startswith('base.layers.')},path/'io-vision-readouts.pt')
    store(opt.state_dict(),path/'optimizer.pt')
    joint.jsonout(dict(step=step,layers=36),path/'ready.json')
    link=public.with_suffix('.link')
    link.unlink(missing_ok=True)
    link.symlink_to(os.path.relpath(path, public.parent), target_is_directory=True)
    link.replace(public)



def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=int,default=4,help='physical examples per rank')
    ap.add_argument('--steps',type=int,default=15000)
    ap.add_argument('--interval',type=int,default=500)
    ap.add_argument('--calibrate',action='store_true')
    ap.add_argument('--remaining-four',action='store_true',help='Add the four-game training expansion from this checkpoint.')
    ap.add_argument('--checkpoint-every',type=int,default=1)
    args=ap.parse_args()
    rank=int(os.getenv('LOCAL_RANK',0));size=int(os.getenv('WORLD_SIZE',1))
    dev=torch.device('cuda',rank);torch.cuda.set_device(dev)
    joint.cuda=lambda _:dev
    cv2.setNumThreads(1);torch.set_num_threads(2)
    if size>1:dist.init_process_group('nccl',timeout=timedelta(minutes=45),device_id=dev)
    RUN.mkdir(parents=True,exist_ok=True)
    known=sorted((RUN/'checkpoints').glob('step-*/ready.json'))
    parent=known[-1].parent if known else PARENT
    step=json.loads((parent/'ready.json').read_text())['step']
    resume_step=step
    codec=joint.Codec(dev);codec.vae.model.eval().requires_grad_(False)
    config_file=RUN/'config.json'
    previous_config=json.loads(config_file.read_text()) if config_file.is_file() else {}
    expansion_step=previous_config.get('remaining_four_from')
    if args.remaining_four and expansion_step is None:
        expansion_step=step+1
    data=Recordings(codec,remaining_four=expansion_step is not None and step+1>=expansion_step)
    model=EventModel(parent,data.labels,dev)
    model.checkpoint_every=args.checkpoint_every
    parameters=[p for p in model.parameters() if p.requires_grad]
    names=('base.path.','base.gennorm.','base.time_embedder.','base.vae2llm.','base.llm2vae.')
    gen=[];sem=[]
    for n,p in model.named_parameters():
        if p.requires_grad:(gen if 'moe_gen' in n or n.startswith(names) else sem).append(p)
    opt=torch.optim.Adafactor([dict(params=gen,lr=.0003),dict(params=sem,lr=.000001)],eps=(1e-20,1e-3),weight_decay=0,foreach=False)
    if known:opt.load_state_dict(torch.load(parent/'optimizer.pt',map_location=dev,mmap=True,weights_only=True))
    fit=data.audit_pairs('train',3)
    fitrows=[r for pair in fit for r in pair]
    from simple_event_audit import guard_continuations
    response_rows=[r for pair in guard_continuations(data,fit) for r in pair]
    replay_with_response=fitrows+response_rows
    response_start=11001
    if rank==0 and not args.calibrate:
        config_path=RUN/'config.json'
        history=[]
        if config_path.is_file():
            previous=json.loads(config_path.read_text())
            history=previous.get('batch_history',[dict(from_step=10001,per_gpu=previous['batch_per_gpu'])])
            history=[entry for entry in history if entry['from_step']<=step]
        log=RUN/'train.jsonl'
        if known and log.is_file():
            lines=log.read_text().splitlines()
            committed=[line for line in lines if json.loads(line)['step']<=step]
            if len(committed)<len(lines):
                partial=log.with_suffix('.partial')
                partial.write_text(''.join(line+'\n' for line in committed))
                partial.replace(log)

        if not history or history[-1]['per_gpu']!=args.batch:
            history.append(dict(from_step=step+1,per_gpu=args.batch))
        joint.jsonout(dict(parent=str(PARENT),world_size=size,batch_per_gpu=args.batch,global_batch=args.batch*size,
                         batch_history=history,
                         total_loss='change-weighted flow + 0.15 * semantic',fit_replay_probability=.20,
                         remaining_four_from=expansion_step,guard_replay_from=response_start,guard_replay_ids=[r['id'] for r in response_rows],
                         fit_ids=[r['id'] for r in fitrows],train_blocks=len(data.splits['train']),
                         steps=args.steps,interval=args.interval),RUN/'config.json')
    def evaluate():
        from simple_event_audit import audit
        if rank==0:
            audit(model,data,fit,step)
            torch.cuda.empty_cache()
        if size>1:dist.barrier()
    if not args.calibrate and not (known and (RUN/f'audit-{step:06d}/summary.json').is_file()):
        evaluate()
    started=time.monotonic()
    while step<args.steps:
        step+=1
        if step==expansion_step and not data.with_remaining_four:
            data=Recordings(codec,remaining_four=True)
            if rank==0 and not args.calibrate:
                config=json.loads(config_file.read_text())
                config['train_blocks']=len(data.splits['train'])
                joint.jsonout(config,config_file)
        rng=random.Random(95101+97*step+rank)
        torch.manual_seed(55111+97*step+rank)
        rows=data.sample(rng,args.batch,replay_with_response if step>=response_start else fitrows)
        items=[data.item(r) for r in rows]
        opt.zero_grad(set_to_none=True)
        flow,semantic=train_loss(model,rows,items,data.labels)
        loss=flow+.15*semantic
        if not torch.isfinite(loss):raise ValueError((step,float(loss)))
        loss.backward()
        if size>1:synchronize_gradients(parameters,size)
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==expansion_step and not args.calibrate:
            new_rows=[r for r in rows if r['source'].get('archive','').startswith('remaining-four/')]
            counts=torch.tensor([sum(r['game']==g for r in new_rows) for g in data.games],
                                device=dev,dtype=torch.int64)
            if size>1:dist.reduce(counts,dst=0)
            if rank==0:
                joint.jsonout(dict(step=step,global_batch=len(rows)*size,
                                   added_clips=dict(zip(data.games,counts.tolist()))),
                              RUN/'remaining-four-first-update.json')
        if step%10==0 or step<=10003 or args.calibrate:
            metrics=torch.tensor([flow.item(),semantic.item(),grad.item(),torch.cuda.max_memory_allocated()/2**30],device=dev)
            if size>1:dist.all_reduce(metrics);metrics/=size
            if rank==0:
                record=dict(step=step,flow=metrics[0].item(),semantic=metrics[1].item(),grad_norm=metrics[2].item(),peak_GiB=metrics[3].item(),time=time.time())
                if args.calibrate:
                    record.update(batch=args.batch,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                                  elapsed=time.monotonic()-started)
                print(record,flush=True)
                if not args.calibrate:
                    with (RUN/'train.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if args.calibrate and step>=resume_step+3:break
        if not args.calibrate and (step%args.interval==0 or step==args.steps):
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if rank==0:save(model,opt,step)
            if size>1:dist.barrier()
            evaluate()
    if size>1:dist.destroy_process_group()


if __name__=='__main__':main()
