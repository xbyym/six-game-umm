"""Maintain the validated semantics while supervising the native generator on matched rule pairs."""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

import joint
from joint import (OUTDIR,WORK,NativeJoint,Video,readrows,vocab,cuda,observed,call,
                   truth,loss_fn,jsonout,checkpoint_model,validate,phrases)
PARENT=OUTDIR/'joint/checkpoints/step-000500'
DEST=OUTDIR/'joint-paired'
joint.DEST=DEST

def transfer_gen(net):
    for i,layer in enumerate(net.base.layers):
        st=torch.load(PARENT/f'layer-{i:02d}.pt',weights_only=True,map_location='cpu',mmap=True)
        layer.load_state_dict({k:v for k,v in st.items() if 'moe_gen' in k},strict=False)
    io=torch.load(PARENT/'io-vision-readouts.pt',weights_only=True,map_location='cpu',mmap=True)
    names=('base.path.','base.gennorm.','base.time_embedder.','base.vae2llm.','base.llm2vae.')
    net.load_state_dict({k:v for k,v in io.items() if k.startswith(names)},strict=False)
    gen=[];semantic=[]
    for k,p in net.named_parameters():
        if p is net.base.words.weight:continue
        (gen if 'moe_gen' in k or k.startswith(names) else semantic).append(p)
    return gen,semantic

class Teacher:
    def __init__(self,net):
        self.h={};self.v={};base=net.base
        # Only frozen targets derived from TRAIN input observations are retained here.
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for f in sorted((WORK/'lance/train').glob('*.pt')):
                z=torch.load(f,weights_only=True,map_location='cpu',mmap=True)
                x=z['slots'].to(cuda(5));last=base.layers[-1]
                h=base.unnorm(x+last.mlp(last.post_attention_layernorm(x))).cpu()
                self.h.update(zip(z['keys'],h));self.v.update(zip(z['images'],z['visual']))
    def loss(self,r,h,v):
        x=r['input'];key=(x['image'],x['rule'],*phrases(x))
        def align(z,y):
            a=F.normalize(z.float(),dim=-1);b=F.normalize(y.to(z.device).float(),dim=-1)
            return (a-b).square().sum(-1).mean()
        return align(h[0],self.h[key])+.5*align(v,self.v[key[0]]).to(h.device)

def pairs_for(train):
    g=defaultdict(list)
    for r in train:
        if r['kind']=='recorded':
            x=r['input'];key=r['source']['episode'].rsplit('-r',1)[0],r['source']['frame'],x['image'],phrases(x)
            g[key].append(r)
    return [v for v in g.values() if len(v)==2 and v[0]['input']['rule']!=v[1]['input']['rule']
            and [a['events'] for a in v[0]['target']['actions']]!=[a['events'] for a in v[1]['target']['actions']]]

def event_weights(row,device):
    weights=torch.ones(8,device=device)
    for j,action in enumerate(row['target']['actions']):
        for event in action['events']:
            f=int(event['frame_in_action'])
            if f not in range(1,5):raise ValueError((row['id'],f))
            weights[4*j+f-1]=3
    return weights

def path_weights(points,height,width):
    yy,xx=torch.meshgrid(torch.arange(height,device=points.device),torch.arange(width,device=points.device),indexing='ij')
    grid=torch.stack((xx,yy),dim=-1)
    centers=points*points.new_tensor([width,height])-.5
    center=torch.stack((centers[:5],centers[4:]))
    distances=(grid[None,:,:,None]-center[:,None,None]).square().sum(-1)
    return 10*torch.exp(-distances/4).amax(-1)

def pixels_for_pair(video,rows,zs,hold,mask,focus=False):
    raw=[video.frames(r) for r in rows]
    gt=[torch.from_numpy(np.ascontiguousarray(y[1:])).to(cuda(5)).float()/255. for y in raw]
    roi=(gt[0]-gt[1]).abs().amax(-1)>.085
    if roi.sum()<16:return zs[0].new_zeros(())
    # The VAE remains frozen. Gradients of this regional loss update predicted latents.
    def decode(z):
        inp=torch.cat((hold[:1].to(cuda(5)),z)).permute(3,0,1,2)[None]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=video.codec.vae.model.decode(inp.bfloat16(),video.codec.vae.scale)
        return (f[0,:,1:].permute(1,2,3,0).float()+1)*.5
    from torch.utils.checkpoint import checkpoint
    a,b=[checkpoint(decode,z,use_reentrant=False) for z in zs]
    diff=F.smooth_l1_loss((a-b)[roi],(gt[0]-gt[1])[roi],beta=.04)
    own=sum(F.smooth_l1_loss(f[roi],y[roi],beta=.04) for f,y in zip((a,b),gt))*.5
    if focus:
        weights=[event_weights(r,a.device)[:,None,None].expand_as(roi) for r in rows]
        def weighted(x,y,w):
            loss=F.smooth_l1_loss(x[roi],y[roi],beta=.04,reduction='none').mean(-1)
            return (loss*w[roi]).sum()/w[roi].sum()
        diff=weighted(a-b,gt[0]-gt[1],torch.maximum(*weights))
        own=sum(weighted(f,y,w) for f,y,w in zip((a,b),gt,weights))*.5
    return diff+own

@torch.no_grad()
def semantic_sample(net,labels,step):
    net.eval();by=defaultdict(list);rng=random.Random(612)
    for r in readrows('val'):
        by[r['game'],any(a['events'] for a in r['target']['actions'])].append(r)
    rows=[r for k in sorted(by) for r in rng.sample(by[k],8)];ok=pos=pp=0
    h=torch.zeros(3,20,20,48,device=cuda(0),dtype=torch.bfloat16)
    for r in rows:
        _,out,*_=call(net,r,observed(r),h,h[1:],h.new_tensor(1.))
        pred=out[0].sigmoid()>=.45;gt=truth(r,labels)[2].bool();match=int(torch.equal(pred,gt))
        ok+=match
        if gt.any():pos+=1;pp+=match
    d=DEST/f'val-{step:06d}';d.mkdir(exist_ok=True);jsonout({'n':len(rows),'correct':ok,'positive':pos,'positive_correct':pp,'split':'validation_stratified_sample'},d/'understanding-sample.json')
    net.train()

def main():
    global DEST
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=5000)
    ap.add_argument('--variant',choices=('baseline','control','trajectory','event','trajectory-event'),default='baseline')
    ap.add_argument('--fork-step',type=int,default=10000)
    args=ap.parse_args()
    baseline=DEST
    if args.variant!='baseline':
        DEST=baseline.parent/f'joint-paired-{args.variant}-from{args.fork_step}'
        joint.DEST=DEST
    oracle=args.variant in ('trajectory','trajectory-event')
    focus=args.variant in ('event','trajectory-event')
    assert json.loads((OUTDIR/'lance/test.json').read_text())['passed'] and (OUTDIR/'qwen_selected/test.json').is_file()
    DEST.mkdir(parents=True,exist_ok=True);torch.set_num_threads(5);torch.manual_seed(9202);rng=random.Random(9202)
    train=readrows('train');labels=vocab(train);net=NativeJoint(labels);gen,sem=transfer_gen(net);net.return_semantics=True;net.event_prior=5.
    teacher=Teacher(net);video=Video();pairs=pairs_for(train);truth_rows=[r for r in train if r['kind']=='recorded']
    if oracle:net.trajectory_episodes=video.episodes
    controls=[r for r in train if r['kind']!='recorded']
    opt=torch.optim.Adafactor([{'params':gen,'lr':.0003},{'params':sem,'lr':.000001}],eps=(1e-20,1e-3),weight_decay=0,foreach=False)
    wordopt=torch.optim.SparseAdam([net.base.words.weight],lr=2e-8)
    cfg=dict(parent_generation_step=500,understanding_reset='standalone Lance selected step 3500',training_rule_pairs=len(pairs),understanding_relative_lr=.000001,generation_relative_lr=.0003,mask_event_bias=5.,source='current RGB and two physical actions; GT events/coordinates/teacher features on loss side only',paired_input='identical noisy input and noise for both rules',frozen_vae=True,state_codes=False,steps=args.steps)
    if args.variant!='baseline':
        cfg.update(variant=args.variant,fork_step=args.fork_step,recorded_player_path=oracle,event_frame_weight=3 if focus else 1)
    if oracle:
        cfg['source']='current RGB, rule and actions; oracle per-frame player XY is provided only to generation for recorded clips'
    jsonout(cfg,DEST/'config.json')
    start=0;known=sorted((DEST/'checkpoints').glob('step-*/ready.json'))
    if not known and args.variant!='baseline':
        parent=baseline/'checkpoints'/f'step-{args.fork_step:06d}'/'ready.json'
        if not parent.exists():raise FileNotFoundError(parent)
        known=[parent]
    if known:
        p=known[-1].parent;start=json.loads(known[-1].read_text())['step']
        for i,layer in enumerate(net.base.layers):layer.load_state_dict(torch.load(p/f'layer-{i:02d}.pt',map_location='cpu',weights_only=True))
        net.load_state_dict(torch.load(p/'io-vision-readouts.pt',map_location='cpu',weights_only=True),strict=False)
        st=torch.load(p/'optim.pt',map_location='cpu',weights_only=True);opt.load_state_dict(st['adaptive']);wordopt.load_state_dict(st['words'])
        rng.setstate(st['python_rng']);torch.set_rng_state(st['torch_rng']);torch.cuda.set_rng_state_all(st['cuda_rng'])
    with (DEST/'train.jsonl').open('a' if start else 'w',buffering=1) as log:
        for step in range(start+1,args.steps+1):
            net.train();pair=step%4 in (1,3);auxonly=step%4==0
            rows=rng.choice(pairs) if pair else [rng.choice(controls if auxonly else truth_rows)]
            image=observed(rows[0]);latent=[video.latents(r,image) for r in rows];hold=latent[0][0];zs=[z for h,z in latent]
            if pair:assert torch.equal(hold,latent[1][0])
            h=hold[1:].float();end=h+torch.randn_like(h)*.30
            t=h.new_tensor(1. if pair and step%8 in (1,3,5) else rng.uniform(.35,1.))
            if auxonly:x=end
            else:x=(1-t)*torch.stack(zs).mean(0)+t*end
            opt.zero_grad(set_to_none=True);wordopt.zero_grad(set_to_none=True)
            outs=[call(net,r,image,hold,x,t) for r in rows]
            vs=[o[0] for o in outs]
            aux=sum(loss_fn(o[1],truth(r,labels)) for o,r in zip(outs,rows))/len(rows)
            anchor=sum(teacher.loss(r,o[2],o[3]) for r,o in zip(rows,outs))/len(rows)
            flow=vs[0].new_zeros(());ci=flow;pix=flow;motion=flow
            if not auxonly:
                for r,v,z in zip(rows,vs,zs):
                    target=((x-z)/t).to(cuda(5));w=1+5*((z-h).abs().mean(-1)/.25).clamp(0,1).to(cuda(5))
                    if oracle:
                        xy=joint.observed_path(video.episodes,r,w.device)
                        w=w+path_weights(xy,w.shape[1],w.shape[2])
                    if focus:
                        w=w*event_weights(r,w.device).reshape(2,4).mean(1)[:,None,None]
                    flow=flow+((v-target).square().mean(-1)*w).sum()/w.sum()/len(rows)
            if pair:
                zd=(zs[1]-zs[0]).to(cuda(5));mag=zd.abs().mean(-1)
                w=(mag/(mag.amax()*.35).clamp_min(.002)).clamp(0,1).square()
                dv=vs[0]-vs[1];target=zd/t.to(cuda(5))
                ci=(F.smooth_l1_loss(dv,target,reduction='none',beta=.03).mean(-1)*w).sum()/w.sum().clamp_min(1)
                motion=(dv.abs().mean(-1)*w).sum()/w.sum().clamp_min(1)
                if step%8==3:
                    predicted=[x.to(cuda(5))-t.to(cuda(5))*v for v in vs]
                    pix=pixels_for_pair(video,rows,predicted,hold,w,focus)
            total=flow+.15*aux+anchor+.9*ci+.25*pix
            if not torch.isfinite(total):raise ValueError(('nonfinite',step))
            total.backward()
            if step==start+1:
                check={k:p.grad.float().norm().item() for k,p in [('gen',net.base.layers[10].self_attn.q_proj_moe_gen.weight),('und',net.base.layers[10].self_attn.q_proj.weight)]}
                assert min(check.values())>0;jsonout(check,DEST/'gradient-check.json')
            opt.step();wordopt.step()
            if step<=4 or step%10 in (0,1):
                rec=dict(step=step,paired=pair,video_supervised=not auxonly,flow=float(flow),semantic=float(aux),alignment=float(anchor),pair_loss=float(ci),pixel=float(pix),branch_motion=float(motion),updated_at=time.time())
                print(rec,flush=True);log.write(json.dumps(rec)+'\n')
            if step==100 or step%500==0:
                if step%500==0:checkpoint_model(net,opt,wordopt,step,rng)
                semantic_sample(net,labels,step)
                validate(net,video,step)
if __name__=='__main__':main()
