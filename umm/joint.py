"""Six-GPU native MoT with causal image/rule/event prefixes and frozen VAE video supervision."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from PIL import Image

from native_features import DIRECTIONS, RAW, LBASE, PROJECT, WORK, IMAGES, phrases, store
from train_understanding import Grounded,FLAGS,OUTDIR,loss_fn,readrows,vocab,jsonout
import model_games as mg
from codec import Codec

DEST=OUTDIR/'joint'
def cuda(i):return torch.device('cuda',i)
def setparam(mod,name,tensor):
    head,_,tail=name.rpartition('.')
    setattr(mod.get_submodule(head),tail,nn.Parameter(tensor))
def rms_unit(x):
    return x.float().square().mean().sqrt().item()

class NativeJoint(nn.Module):
    def __init__(self,labels):
        super().__init__()
        # Preserve the exact training checkpoint's original FSDP registration order.
        snaps=[torch.load(LBASE/f'rank-{i}.pt',mmap=True,map_location='cpu',weights_only=True)['model'] for i in range(6)]
        base=mg.Joint(restore=True)
        def flat(key):return torch.cat([s['_fsdp_wrapped_module.'+key+'_flat_param'] for s in snaps])
        def restore(module,key,device,skip=False):
            value=flat(key+'._fsdp_wrapped_module.')
            n=0
            for name,p in list(module.named_parameters()):
                count=p.numel()
                if not skip:setparam(module,name,value[n:n+count].reshape(p.shape).to(device,copy=True))
                n+=count
            assert 0<=len(value)-n<6
        # The original root parameters precede parameters in unwrapped submodules.
        root=flat('');n=0
        for name,p in list(base.named_parameters()):
            first=name.split('.')[0]
            if first in ('vision','layers','words','lm_head'):continue
            dest=cuda(5) if first in ('unnorm','gennorm','llm2vae') else cuda(0)
            setparam(base,name,root[n:n+p.numel()].reshape(p.shape).to(dest));n+=p.numel()
        assert 0<=len(root)-n<6,(len(root),n)
        restore(base.vision,'vision',cuda(0));base.vision.cuda(0)
        # Use the same windowed FlashAttention implementation as the validated expert.
        from modeling.vit.qwen2_5_vl_vit import Qwen2_5_VLVisionFlashAttention2
        for block in base.vision.blocks:
            block.attn.forward=MethodType(Qwen2_5_VLVisionFlashAttention2.forward,block.attn)
        # Leave room on GPU 5 for the frozen VAE's two differentiable video decodes.
        self.places=([0]*3+[1]*8+[2]*7+[3]*7+[4]*8+[5]*3)
        for i,layer in enumerate(base.layers):
            restore(layer,f'layers.{i}',cuda(self.places[i]))
        restore(base.words,'words',torch.device('cpu'))
        base.words.sparse=True
        base.lm_head=nn.Identity();base.bits=nn.Identity()
        base.pos=base.pos.to(cuda(0))
        # FSDP's original mixed-precision path exposed a BF16 scale in RMSNorm.
        # Keep FP32 master weights but preserve that forward dtype for masked writes.
        def native_norm(unit,x):
            f=x.float()
            scaled=(f*torch.rsqrt(f.square().mean(-1,keepdim=True)+unit.variance_epsilon)).to(x.dtype)
            return unit.weight.to(x.dtype)*scaled
        for unit in base.modules():
            if type(unit).__name__=='Qwen2RMSNorm':
                unit.forward=MethodType(native_norm,unit)
        self.base=base;self.labels=labels
        ck=torch.load(OUTDIR/'lance/best.pt',map_location='cpu',weights_only=True)
        assert list(map(list,ck['labels']))==list(map(list,labels))
        aux=Grounded(torch.load(WORK/'lance/native_tail.pt',map_location='cpu',weights_only=True),*map(len,labels))
        aux.load_state_dict(ck['model'])
        with torch.no_grad():
            for name in ('up_proj','gate_proj','down_proj'):
                getattr(base.layers[-1].mlp,name).weight.copy_(getattr(aux,name).weight)
            base.layers[-1].post_attention_layernorm.weight.copy_(aux.scale)
            base.unnorm.weight.copy_(aux.outscale)
        for name in ('scale','outscale','up_proj','gate_proj','down_proj'):delattr(aux,name)
        self.aux=aux.cuda(5)
        self.rune=labels[1].index('纹章');self.player=labels[1].index('人物脚点')
    def text(self,s):
        return self.base.words(torch.tensor(self.base.tokenizer.encode(s,add_special_tokens=False).ids)).to(cuda(0))
    def encode_image(self,image):
        return self.base.vision_tokens(image)
    def prepare_tokens(self,image,xin,rule,actions,hold,noisy,t,trajectory=None,*,block_frame=0,build_mask=True):
        base=self.base;D=cuda(0)
        vis=checkpoint(self.encode_image,image,use_reentrant=False) if self.training else self.encode_image(image)
        # Obtain the initial foot strictly from the observed image, using the trained visual readout.
        with torch.no_grad():
            vv=vis.detach().to(cuda(5))[None];p=self.aux.patch(vv).transpose(1,2).reshape(1,128,12,12).contiguous()
            p=p+self.aux.conv(p);ix=self.aux.heat(p).flatten(2)[0,self.player].argmax()
            off=self.aux.offset(p).reshape(1,-1,2,144)[0,self.player,:,ix].float().sigmoid()
            foot=((self.aux.grid[ix]+off)/12).to(D)
        text=[self.text(rule),self.text('动作：'+actions[0]),base.event[None],self.text('动作：'+actions[1]),base.event[None]]
        device_xy=foot
        paths=[]
        for j,a in enumerate(xin):
            dx=foot.new_tensor(DIRECTIONS[a['move']])*foot.new_tensor([32/256,22/256])
            xy=(device_xy[None]+torch.arange(5,device=D)[:,None]*dx[None]/4).clamp(0.,1.)
            if trajectory is not None:
                xy=trajectory[4*j:4*j+5]
            device_xy=xy[-1]
            diff=torch.cat((torch.zeros_like(xy[:1]),xy[1:]-xy[:-1]))
            paths.append(base.path(torch.cat((xy,diff,torch.arange(5,device=D)[:,None]/4),-1)))
        pos=base.pos[:,:20,:20];anchor=base.vae2llm(hold[0])+pos[0]
        v=base.vae2llm(noisy)+pos[1:]+base.time_embedder(t.reshape(1))[0]
        parts=[vis,*text,anchor.flatten(0,1),*paths,v[0].flatten(0,1),v[1].flatten(0,1)]
        lengths=list(map(len,parts));bounds=np.cumsum([0]+lengths).tolist()
        n=bounds[-1]
        bias=None
        if build_mask:
            group=torch.repeat_interleave(torch.arange(11,device=D),torch.tensor(lengths,device=D))
            reads=[(0,),(0,1),(0,1,2),(0,1,2,3),(0,1,2,3,4),(0,1,2,3,4,5),(6,), (7,), (7,8),
                   (0,1,2,3,6,7,9),(0,1,2,3,4,5,6,7,8,9,10)]
            table=torch.tensor([[k in row for k in range(11)] for row in reads],device=D)
            allow=table[group[:,None],group[None,:]]
            bias=torch.zeros(allow.shape,device=D,dtype=torch.bfloat16).masked_fill_(~allow,-torch.inf)
            for j in (3,5):
                bias+=((group[:,None]>=9)&(group[None,:]==j)).to(bias.dtype)*getattr(self,'event_prior',2.8)
            bias=F.pad(bias,(0,-n%8))[:,:n]
        axis=torch.arange(18,18+sum(lengths[1:6]),device=D)
        path_time=torch.cat([torch.arange(5,device=D)+4*j for j in (0,1)])
        path_pos=path_time[:,None].expand(-1,3)
        if trajectory is not None:
            points=torch.cat((trajectory[:5],trajectory[4:]))
            path_pos=torch.cat((path_time[:,None],points.flip(1)*20),dim=1)
        pos3=torch.cat((mg.coords_grid(12,0,D),axis[:,None].expand(-1,3),mg.coords_grid(20,0,D),
                        path_pos,
                        mg.coords_grid(20,4,D),mg.coords_grid(20,8,D))).float()
        if block_frame:
            pos3[:,0]+=block_frame
        freq=1e6**(-torch.arange(0,128,2,device=D).float()/128)
        angle=torch.cat([pos3[:,j:j+1]*s for j,s in enumerate(freq.split([16,24,24]))],1).repeat(1,2)
        cs,sn=angle.cos().bfloat16(),angle.sin().bfloat16()
        und=torch.arange(bounds[6],device=D);gen=torch.arange(bounds[6],n,device=D)
        return torch.cat(parts).bfloat16(),bounds,bias,(cs,sn),und,gen,vis

    def forward(self,image,xin,rule,actions,hold,noisy,t,trajectory=None):
        x,bounds,bias,(cs,sn),und,gen,vis=self.prepare_tokens(image,xin,rule,actions,hold,noisy,t,trajectory)
        base=self.base
        n=len(x)
        previous=-1
        for depth,layer in enumerate(base.layers):
            i=self.places[depth];dev=cuda(i)
            if i!=previous:
                x=x.to(dev);mask=mg.MaskList([F.pad(bias.to(dev),(0,-n%8))[:,:n]])
                rope=(cs.to(dev),sn.to(dev));uu=und.to(dev);gg=gen.to(dev);previous=i
            def run(x,layer=layer,mask=mask,rope=rope,uu=uu,gg=gg):
                return layer(x,[n],mask,rope,uu,gg,mode_forward='validation')
            x=checkpoint(run,x,use_reentrant=False) if self.training else run(x)
        h=base.unnorm(x[[bounds[3],bounds[5]]])[None]
        evidence=self.aux.from_hidden(h,vis.to(cuda(5))[None],self.rune)
        velocity=base.llm2vae(base.gennorm(x[bounds[9]:])).reshape_as(noisy).float()
        if getattr(self,'return_semantics',False):return velocity,evidence,h,vis
        return velocity,evidence

def truth(r,labels):
    E,K=map(len,labels);e=torch.zeros(1,2,E);f=torch.zeros(1,2,len(FLAGS))
    xy=torch.zeros(1,K,2);valid=torch.zeros(1,K,dtype=torch.bool);col=torch.tensor([-1])
    for j,a in enumerate(r['target']['actions']):
        for z in a['events']:e[0,j,labels[0].index(z['name'])]=1
        f[0,j]=torch.tensor([float(a[k]) if a[k] is not None else -1. for k in FLAGS])
    for q in r['target']['points']:
        if q['use_for_point_loss']:
            k=labels[1].index(q['name']);xy[0,k]=torch.tensor(q['xy']);valid[0,k]=True
    if 'rune_color' in r['target'] and valid[0,labels[1].index('纹章')]:col[0]=int(r['target']['rune_color']=='紫')
    present=valid.float().masked_fill(~valid,-1)
    if r['game'] in ('ruins','marsh'):present[0,labels[1].index('水涡' if r['game']=='ruins' else '纹章')]=0
    return (None,None,*(t.to(cuda(5)) for t in (e,f,xy,valid,col,present)))

class Video:
    def __init__(self):
        self.episodes={r['id']:r for r in (json.loads(l) for l in (RAW/'dataset-v2/episodes.jsonl').open())}
        self.codec=Codec(cuda(5));self.codec.vae.model.requires_grad_(False).eval()
    def frames(self,r):
        ep=self.episodes[r['source']['episode']]
        cap=cv2.VideoCapture(str(RAW/'dataset-v2'/ep['video']));k=r['source']['frame']
        cap.set(cv2.CAP_PROP_POS_FRAMES,k);imgs=[]
        for _ in range(9):
            ok,bgr=cap.read();assert ok
            imgs.append(cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(320,320),interpolation=cv2.INTER_CUBIC))
        cap.release();return np.stack(imgs)
    def latents(self,r,img):
        if r['kind']!='recorded':
            # No target movie for interventions. The video path receives no loss here.
            dummy=torch.zeros(3,20,20,48,device=cuda(0),dtype=torch.bfloat16)
            return dummy,None
        ep=self.episodes[r['source']['episode']];k=r['source']['frame']//8
        p=RAW/'native-320-targets'/ep['id']/f'{k}.pt'
        if not p.exists():p=WORK/'supplement_video_targets'/ep['id']/f'{k}.pt'
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True);raw=self.frames(r)
            store({'z':self.codec.encode(raw).cpu().half(),'hold':self.codec.encode(np.repeat(raw[:1],9,0)).cpu().half(),'source':ep['decoded_rgb_sha256']},p)
        z=torch.load(p,map_location='cpu',weights_only=True);assert z['source']==ep['decoded_rgb_sha256']
        return z['hold'].to(cuda(0),dtype=torch.bfloat16),z['z'][1:].to(cuda(0),dtype=torch.float32)
def observed(row):
    with Image.open(IMAGES/row['input']['image']) as im:
        return torch.from_numpy(np.array(im.convert('RGB'))).to(cuda(0))
def observed_path(episodes,row,device):
    src=row['source']
    points=episodes[src['episode']]['observed_xy'][src['frame']:src['frame']+9]
    if len(points)!=9:
        raise ValueError(row['id'])
    return torch.as_tensor(points,device=device,dtype=torch.float32)

def call(net,r,im,hold,x,t):
    trajectory=None
    if getattr(net,'trajectory_episodes',None) is not None and r['kind']=='recorded':
        trajectory=observed_path(net.trajectory_episodes,r,im.device)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        return net(im,r['input']['actions'],r['input']['rule'],phrases(r['input']),hold,x,t,trajectory)
def val_cases():
    from collections import defaultdict
    groups=defaultdict(dict); selected=[]
    for r in readrows('val'):
        if r['kind']!='recorded':continue
        name=r['source']['episode'];gx=(r['game'],name.rsplit('-r',1)[0],r['source']['frame'],r['input']['image'],phrases(r['input']))
        groups[gx][r['input']['rule']]=r
    for game in sorted({k[0] for k in groups}):
        pairs=[v for k,v in groups.items() if k[0]==game and len(v)==2 and len({str([a['events'] for a in r['target']['actions']]) for r in v.values()})==2]
        random.Random(410).shuffle(pairs);selected.extend(list(p.values()) for p in pairs[:2])
    return selected

@torch.no_grad()
def validate(net,video,step):
    net.eval();out=DEST/f'val-{step:06d}';out.mkdir(exist_ok=True);scores=[]
    for group in val_cases():
        rows=list(group);films=[video.frames(r) for r in rows];delta=np.abs(films[0][1:].astype('float32')-films[1][1:].astype('float32')).max(-1)>25
        if delta.sum()<24:continue
        im=observed(rows[0]);hold,_=video.latents(rows[0],im)
        gen=torch.Generator(device=cuda(0)).manual_seed(5119)
        start=hold[1:].float()+.3*torch.randn(hold[1:].shape,device=cuda(0),generator=gen)
        for j,r in enumerate(rows):
            x=start.clone()
            for t in (1.,.75,.5,.25):
                v,*_=call(net,r,im,hold,x,x.new_tensor(t));x=x-.25*v.to(x.device)
            frames=video.codec.decode(torch.cat((hold[:1].to(cuda(5)),x.to(cuda(5)))))
            f=frames[1:].astype('float32');ds=[np.abs(f-y[1:].astype('float32'))[delta].mean().item() for y in films]
            scores.append({'id':r['id'],'own_mae':ds[j],'other_mae':ds[1-j],'correct':bool(ds[j]<ds[1-j])})
            if len(scores)<=4:
                import subprocess
                subprocess.run(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','320x320','-r','4','-i','-','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(out/(r['id']+'.mp4'))],input=frames.tobytes(),check=True)
    jsonout(dict(step=step,unit='nearest matching rule on the differing validation pixels',correct=sum(r['correct'] for r in scores),n=len(scores),cases=scores),out/'metrics.json')
    net.train();return scores

def checkpoint_model(net,opt,wordopt,step,rng):
    path=DEST/'checkpoints'/f'step-{step:06d}';path.mkdir(parents=True,exist_ok=True)
    # FP32 model weights and optimizer are sharded by layer for recoverable saves.
    for i,layer in enumerate(net.base.layers):
        store({n:x.detach().cpu() for n,x in layer.state_dict().items()},path/f'layer-{i:02d}.pt')
    other={n:x.detach().cpu() for n,x in net.state_dict().items() if not n.startswith('base.layers.')}
    store(other,path/'io-vision-readouts.pt')
    store(dict(adaptive=opt.state_dict(),words=wordopt.state_dict(),python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),path/'optim.pt')
    jsonout(dict(step=step,layers=36),path/'ready.json')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=5000);args=ap.parse_args()
    # Both comparisons are completed first. The Lance expert is reused by the UMM.
    for m in ('qwen','lance'):
        receipt=json.loads((OUTDIR/('qwen_selected' if m=='qwen' else m)/'test.json').read_text());assert receipt['split']=='test' and (m!='lance' or receipt['passed']),m
    DEST.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6);cv2.setNumThreads(1);torch.manual_seed(8429)
    train=readrows('train');labels=vocab(train);net=NativeJoint(labels);video=Video()
    pkg=net.base.words.weight
    dense=[p for p in net.parameters() if p is not pkg]
    opt=torch.optim.Adafactor(dense,lr=.0003,eps=(1e-20,1e-3),weight_decay=.0,foreach=False)
    wordopt=torch.optim.SparseAdam([pkg],lr=2e-6)
    rng=random.Random(15302);actual=[r for r in train if r['kind']=='recorded'];control=[r for r in train if r['kind']!='recorded']
    pos=[r for r in actual if any(a['events'] for a in r['target']['actions'])]
    cf=[r for r in control if any(a['events'] for a in r['target']['actions'])]
    jsonout(dict(train_rows=len(train),video_rows=len(actual),control_aux_rows=len(control),understanding=OUTDIR.joinpath('lance/best.pt').as_posix(),source=LBASE.as_posix(),past_target_state_codes=False,vae_trainable=0,trainable_params=sum(p.numel() for p in net.parameters()),evaluation_interval=500,batch=1,optimizer='Adafactor, embedding SparseAdam',input='observed RGB, rule, two physical actions; motion prior from predicted foot and actions',validation='paired rules, equal RGB/actions, differing GT future; no formal test video used',steps=args.steps),DEST/'config.json')
    start=0;known=sorted((DEST/'checkpoints').glob('step-*/ready.json'))
    if known:
        p=known[-1].parent;start=json.loads(known[-1].read_text())['step']
        for i,layer in enumerate(net.base.layers):layer.load_state_dict(torch.load(p/f'layer-{i:02d}.pt',weights_only=True,map_location='cpu'))
        net.load_state_dict(torch.load(p/'io-vision-readouts.pt',weights_only=True,map_location='cpu'),strict=False)
        s=torch.load(p/'optim.pt',weights_only=True,map_location='cpu');opt.load_state_dict(s['adaptive']);wordopt.load_state_dict(s['words'])
        rng.setstate(s['python_rng']);torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng'])
    with (DEST/'train.jsonl').open('a',buffering=1) as log:
        for step in range(start+1,args.steps+1):
            net.train();aux_only=step%5==0
            pool=(cf if step%10==0 else control) if aux_only else (pos if step%3==0 else actual)
            row=rng.choice(pool);image=observed(row);hold,z=video.latents(row,image)
            h=hold[1:].float();endpoint=h+.3*torch.randn_like(h);t=h.new_tensor(1. if step%4==1 else rng.uniform(.05,1.))
            x=endpoint if z is None else (1.-t)*z+t*endpoint
            opt.zero_grad(set_to_none=True);wordopt.zero_grad(set_to_none=True)
            v,res=call(net,row,image,hold,x,t)
            if z is not None:
                target=(endpoint-z).to(cuda(5));change=(z-h).abs().mean(-1).to(cuda(5))
                weight=1+5*(change/.25).clamp(0,1)
                flow=((v-target).square().mean(-1)*weight).sum()/weight.sum()
            else:flow=v.sum()*0
            aux=loss_fn(res,truth(row,labels));loss=flow+.15*aux
            if not torch.isfinite(loss):raise ValueError((step,'nonfinite loss'))
            loss.backward()
            if step==start+1:
                checks={name:rms_unit(p.grad) for name,p in [('generation',net.base.layers[10].self_attn.q_proj_moe_gen.weight),('understanding',net.base.layers[10].self_attn.q_proj.weight),('final_expert',net.base.layers[-1].mlp.down_proj.weight)]}
                assert all(np.isfinite(v) and v>0 for v in checks.values()),checks
                jsonout(dict(step=step,grad_rms=checks,source_id=row['id']),DEST/'gradient-check.json')
            opt.step();wordopt.step()
            if step<=4 or step%10 in (0,1):
                rec=dict(step=step,flow=float(flow.detach()),semantic=float(aux.detach()),video_supervised=z is not None,id=row['id'],updated_at=time.time())
                log.write(json.dumps(rec)+'\n');print(rec,flush=True)
            if step%500==0:
                checkpoint_model(net,opt,wordopt,step,rng)
                validate(net,video,step)
if __name__=='__main__':main()
