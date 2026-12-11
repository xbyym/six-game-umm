"""Supervised native terminal FFN and grounding/readout training; select only on val."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from native_features import PROJECT, WORK, phrases, store

from runtime_paths import OUTDIR
METRICS=('events_exact','positive_events_exact','interaction_exact','point_at_6px')
FLAGS=('operated_station','entered_station','on_station_before','on_station_after','required_button_pressed','new_activation')
DECISIONS=(0.35,0.45,0.5,0.55,0.65)
def readrows(split):
    return [json.loads(l) for l in (WORK/(split+'.jsonl')).open()]
def jsonout(obj,path):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));os.replace(tmp,path)
def vocab(rows):
    return (sorted({e['name'] for r in rows for a in r['target']['actions'] for e in a['events']}),
            sorted({p['name'] for r in rows for p in r['target']['points'] if p['use_for_point_loss']}))

class Data:
    def __init__(self,model,split,labels):
        self.rows=rows=readrows(split)
        en,pn=labels
        slots={};ids={};vs=[];offset=0
        for p in sorted((WORK/model/split).glob('*.pt')):
            x=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
            vs.append(x['visual'])
            for j,i in enumerate(x['images']):ids[i]=offset+j
            offset+=len(x['images'])
            slots.update(zip(x['keys'],x['slots']))
        self.visual=torch.cat(vs)
        def key(r):return (r['input']['image'],r['input']['rule'],*phrases(r['input']))
        self.h=torch.stack([slots[key(r)] for r in rows]).cuda()
        self.ix=torch.tensor([ids[r['input']['image']] for r in rows])
        N=len(rows);K=len(pn)
        ev=torch.zeros(N,2,len(en));flags=torch.zeros(N,2,len(FLAGS))
        xy=torch.zeros(N,K,2);valid=torch.zeros(N,K,dtype=torch.bool)
        color=torch.full((N,),-1,dtype=torch.long)
        for i,r in enumerate(rows):
            for j,a in enumerate(r['target']['actions']):
                for e in a['events']:ev[i,j,en.index(e['name'])]=1
                flags[i,j]=torch.tensor([float(a[k]) if a[k] is not None else -1. for k in FLAGS])
            for p in r['target']['points']:
                if p['use_for_point_loss']:
                    j=pn.index(p['name']);valid[i,j]=1;xy[i,j]=torch.tensor(p['xy'])
            if r['target'].get('rune_color') and valid[i,pn.index('纹章')]:
                color[i]=int(r['target']['rune_color']=='紫')
        self.ev=ev.cuda();self.flags=flags.cuda();self.xy=xy.cuda();self.valid=valid.cuda();self.color=color.cuda()
        self.pos=ev.any(-1).any(-1).nonzero().flatten()
        self.neg=(~ev.bool().any(-1).any(-1)).nonzero().flatten()
        # For evaluation count each image/noun question once, like points_{split}.jsonl.
        seen=set();self.unique=valid.clone()
        for i,r in enumerate(rows):
            for j in valid[i].nonzero().flatten().tolist():
                k=r['input']['image'],j
                if k in seen:self.unique[i,j]=False
                seen.add(k)
        self.unique=self.unique.cuda()
        present=valid.float().masked_fill(~valid,-1.)
        for i,r in enumerate(rows):
            if r['game'] in ('ruins','marsh'):
                present[i,pn.index('水涡' if r['game']=='ruins' else '纹章')]=0.
        self.present=present.cuda()
    def batch(self,ii):
        g=ii.cuda()
        return (self.h[g],self.visual[self.ix[ii]].cuda(),self.ev[g],self.flags[g],self.xy[g],self.valid[g],self.color[g],self.present[g])
    def sample(self,size):
        p=self.pos[torch.randint(len(self.pos),(size//2,))]
        n=self.neg[torch.randint(len(self.neg),(size-len(p),))]
        return torch.cat((p,n))

class Grounded(nn.Module):
    def __init__(self,native,E,K):
        super().__init__()
        state=native['mlp'];mid,dim=state['up_proj.weight'].shape
        self.up_proj=nn.Linear(dim,mid,bias=False)
        self.gate_proj=nn.Linear(dim,mid,bias=False)
        self.down_proj=nn.Linear(mid,dim,bias=False)
        for n in ('up_proj','gate_proj','down_proj'):getattr(self,n).weight.data.copy_(state[n+'.weight'])
        self.scale=nn.Parameter(native['scale'].float().clone());self.outscale=nn.Parameter(native['outscale'].float().clone())
        w=128
        self.patch=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,w),nn.GELU())
        self.conv=nn.Sequential(nn.Conv2d(w,w,3,padding=1),nn.GroupNorm(8,w),nn.GELU(),nn.Conv2d(w,w,3,padding=1),nn.GELU())
        self.heat=nn.Conv2d(w,K,1);self.offset=nn.Conv2d(w,2*K,1)
        self.local=nn.Linear(w+2,16)
        self.action=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU())
        self.read=nn.Sequential(nn.Linear(256+K*16,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.1),nn.Linear(384,E+len(FLAGS)))
        self.visible=nn.Linear(w,K);self.color=nn.Linear(w,2);self.k=K;self.e=E
        yy,xx=torch.meshgrid(torch.arange(12),torch.arange(12),indexing='ij')
        self.register_buffer('grid',torch.stack((xx,yy),-1).reshape(144,2).float())
    def forward(self,h,vis,rune):
        def norm(x,s):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)*s).to(h.dtype)
        z=norm(h,self.scale)
        h=norm(h+self.down_proj(F.silu(self.gate_proj(z))*self.up_proj(z)),self.outscale)
        return self.from_hidden(h,vis,rune)
    def from_hidden(self,h,vis,rune):
        v=self.patch(vis).transpose(1,2).reshape(-1,128,12,12).contiguous()
        v=v+self.conv(v);b=len(h)
        heat=self.heat(v).flatten(2).float()
        offs=self.offset(v).reshape(b,self.k,2,144).transpose(-1,-2).float().sigmoid()
        prob=heat.softmax(-1)
        xy=(prob[...,None]*(self.grid+offs)).sum(-2)/12.
        features=prob.to(v.dtype)@v.flatten(2).transpose(-1,-2)
        local=self.local(torch.cat((features,xy.to(features.dtype)),-1)).flatten(1)
        result=self.read(torch.cat((self.action(h),local[:,None].expand(-1,2,-1)),-1)).float()
        return result[:,:,:self.e],result[:,:,self.e:],heat,offs,self.color(features[:,rune]).float(),self.visible(v.amax((-1,-2))).float()

def loss_fn(out,batch):
    logits,ff,heat,offset,co,vis=out;_,_,ev,flags,xy,valid,color,present=batch
    event=F.binary_cross_entropy_with_logits(logits,ev,pos_weight=logits.new_full((ev.size(-1),),10.))
    flags_loss=F.binary_cross_entropy_with_logits(ff[flags>=0],flags[flags>=0],pos_weight=ff.new_tensor(2.))
    scaled=xy*(12/256);cell=scaled.long().clamp(0,11);target=cell[...,1]*12+cell[...,0]
    loc=F.cross_entropy(heat[valid],target[valid])
    sel=offset.gather(2,target[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
    off=F.smooth_l1_loss(sel[valid],(scaled-cell).clamp(0,1)[valid],beta=.15)
    col=F.cross_entropy(co[color>=0],color[color>=0]) if (color>=0).any() else co.sum()*0
    return 4*event+flags_loss+loc+3*off+.3*col+.2*F.binary_cross_entropy_with_logits(vis[present>=0],present[present>=0])

def ratio(x,m):
    return [int((x&m).sum()),int(m.sum())]
def rate(pair):return pair[0]/max(1,pair[1])

@torch.no_grad()
def evaluate(net,data,labels,threshold=None,detail=False):
    net.eval();E=len(labels[0]);rune=labels[1].index('纹章')
    preds=[];inter=[];points=[];colors=[];visible=[]
    for i in range(0,len(data.rows),64):
        ii=torch.arange(i,min(i+64,len(data.rows)))
        b=data.batch(ii)
        with torch.autocast('cuda',dtype=torch.bfloat16): ev,ff,heat,offs,col,vis=net(b[0],b[1],rune)
        idx=heat.argmax(-1)
        off=offs.gather(2,idx[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
        points.append((net.grid[idx]+off)*256/12);preds.append(ev.sigmoid());inter.append(ff.sigmoid());colors.append(col.argmax(-1));visible.append(vis>0)
    prob=torch.cat(preds);flags=(torch.cat(inter)>.5)==data.flags.bool();points=torch.cat(points)
    distance=(points-data.xy).square().sum(-1).sqrt()
    colors=torch.cat(colors)==data.color
    visible=torch.cat(visible)
    pos=data.ev.bool().any(-1).any(-1)
    subset=torch.ones_like(pos)
    def measure(t,sel):
        pred=prob>=t;ev=(pred==data.ev.bool()).all(-1).all(-1);oper=flags[:,:,0].all(-1)
        m=data.unique&sel[:,None]
        return {'events_exact':ratio(ev,sel),'positive_events_exact':ratio(ev,pos&sel),'interaction_exact':ratio(oper,sel),
                'point_at_6px':ratio(distance<=6,m),'negative_events_exact':ratio(ev,(~pos)&sel),
                'entered_both_exact':ratio(flags[:,:,1].all(-1),sel),'rune_color_rows':ratio(colors,(data.color>=0)&sel)}
    def score(m):
        xs=[rate(m[k]) for k in METRICS];return min(xs)+sum(xs)/400.
    if threshold is None:
        threshold=max(DECISIONS,key=lambda t:score(measure(t,subset)))
    m=measure(threshold,subset);res={'threshold':threshold,'metrics':m,'selection_score':score(m)}
    if detail:
        for key in ('game','kind'):
            res[key]={v:measure(threshold,torch.tensor([r[key]==v for r in data.rows],device='cuda')) for v in sorted({r[key] for r in data.rows})}
        absent=data.present==0
        res['explicit_absence_rows']=ratio(~visible,absent)
        res['objects']={p:ratio(distance[:,j]<=6,data.unique[:,j]) for j,p in enumerate(labels[1])}
        pred=prob>=threshold; gt=data.ev.bool()
        res['event_labels']={p:{'gt':int(gt[:,:,j].sum()),'pred':int(pred[:,:,j].sum()),'correct_positive':int((pred[:,:,j]&gt[:,:,j]).sum())} for j,p in enumerate(labels[0])}
        res['rune_controlled_on_path_door_timing']={}
        for timing in ('first','second','wait'):
            sel=torch.tensor([r['kind']=='controlled' and '-on_path-' in r['id'] and r['id'].endswith('-'+timing) for r in data.rows],device='cuda')
            ds=[labels[0].index(n) for n in ('金门打开','紫门打开')]
            ok=(pred[:,:,ds]==gt[:,:,ds]).all(-1).all(-1)
            res['rune_controlled_on_path_door_timing'][timing]=ratio(ok,sel)
        records=[]
        for i,r in enumerate(data.rows):
            records.append({'id':r['id'],'game':r['game'],'gt':[[e['name'] for e in a['events']] for a in r['target']['actions']],
                'prediction':[[labels[0][j] for j in ix.nonzero().flatten().tolist()] for ix in pred[i].cpu()],
                'operated_correct':flags[i,:,0].tolist()})
        res['predictions']=records
    return res

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('--steps',type=int,default=5000);ap.add_argument('--batch',type=int,default=80)
    ap.add_argument('--text-read',action='store_true');ap.add_argument('--test',action='store_true');ap.add_argument('--validation-details',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(8429);torch.set_float32_matmul_precision('high')
    dec=Grounded;reader=Data
    if args.text_read:
        assert args.model=='qwen'
        from qwen_text_read import TextGrounded,TextData
        dec,reader=TextGrounded,TextData
    d=WORK/args.model;out=OUTDIR/(args.model+('_text_read' if args.text_read else ''));out.mkdir(parents=True,exist_ok=True)
    labels=vocab(readrows('train'));rune=labels[1].index('纹章')
    net=dec(torch.load(d/'native_tail.pt',map_location='cpu',weights_only=True),*map(len,labels)).cuda()
    best_file=out/'best.pt'
    if args.test or args.validation_details:
        split='val' if args.validation_details else 'test'
        ss=torch.load(best_file,weights_only=True,map_location='cpu');net.load_state_dict(ss['model'])
        result=evaluate(net,reader(args.model,split,labels),labels,ss['threshold'],True)
        records=result.pop('predictions')
        with (out/(split+'_predictions.jsonl')).open('w') as f:
            for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        result.update(step=ss['step'],passed=all(rate(result['metrics'][k])>=.90 for k in METRICS),split=split,state_code_output=False)
        jsonout(result,out/(split+'.json'));print(split,result['metrics'],result['passed']);return
    train=reader(args.model,'train',labels);val=reader(args.model,'val',labels)
    old=[p for n,p in net.named_parameters() if n.startswith(('up_proj','gate_proj','down_proj')) or n in ('scale','outscale')]
    new=[p for p in net.parameters() if id(p) not in {id(q) for q in old}]
    opt=torch.optim.AdamW([{'params':old,'lr':1.8e-5},{'params':new,'lr':8e-4}],weight_decay=.01,fused=True)
    jsonout(dict(base=str(d/'native_tail.pt'),native_trainable=sum(p.numel() for p in old),task_trainable=sum(p.numel() for p in new),events=labels[0],objects=labels[1],metrics=METRICS,gate=.9,selection='val only',supervision=list(FLAGS)+['named_events','visible_object_xy','visible_rune_color','explicit_absence'],batch_size=args.batch,seed=8429),out/'config.json')
    best=-1;beststep=0
    with (out/'validation.jsonl').open('w',buffering=1) as log:
        for step in range(1,args.steps+1):
            net.train();ii=train.sample(args.batch);b=train.batch(ii)
            lr_scale=min(1.,step/75.)*(.15+.85*.5*(1+math.cos(math.pi*step/args.steps)))
            for group,lr in zip(opt.param_groups,(1.8e-5,8e-4)):group['lr']=lr*lr_scale
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=loss_fn(net(b[0],b[1],rune),b)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            if step%100==0:print('train',step,float(loss.detach()),flush=True)
            if step in (100,250) or step%500==0:
                result=evaluate(net,val,labels);result['step']=step;print('val',step,result,flush=True)
                log.write(json.dumps(result)+'\n')
                if result['selection_score']>best:
                    best=result['selection_score'];beststep=step
                    state={n:v.detach().cpu() for n,v in net.state_dict().items()}
                    store(dict(model=state,step=step,threshold=result['threshold'],labels=labels),best_file)
                if step>=2500 and step-beststep>=1500:break
    print('selected',beststep,flush=True)

if __name__=='__main__':main()
