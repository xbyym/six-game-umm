"""Render fixed held-out rule pairs with two consecutive native UMM sampling blocks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import subprocess
from types import MethodType

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn

import joint
from joint import Codec, Grounded, OUTDIR, PROJECT, WORK, Video, phrases, readrows, vocab
from modeling.vit.qwen2_5_vl_vit import Qwen2_5_VLVisionFlashAttention2

GAMES={'ruins':'遗迹','freight':'货运','cloister':'回廊','garden':'花园','ferry':'渡口','marsh':'沼泽'}
RULES={'ruins':('同色门打开','异色门打开'),'freight':('磁铁拉近箱子','磁铁推远箱子'),
       'cloister':('巡游者靠近铃声','巡游者远离铃声'),'garden':('水流向手柄一侧','水流向手柄对侧'),
       'ferry':('渡船驶向旗帜一侧','渡船驶向旗帜对侧'),'marsh':('顺箭头漂移','逆箭头漂移')}
from runtime_paths import FONT

def compact_linears(module):
    for sub in module.modules():
        if isinstance(sub,(nn.Linear,nn.Conv3d,nn.Conv2d)):
            sub.to(torch.bfloat16)

def rms_forward(unit,x):
    f=x.float()
    return unit.weight.to(x.dtype)*(f*torch.rsqrt(f.square().mean(-1,keepdim=True)+unit.variance_epsilon)).to(x.dtype)

class StreamLayer(nn.Module):
    def __init__(self,layer,state):
        super().__init__()
        layer.load_state_dict(state,strict=True,assign=True)
        compact_linears(layer)
        for unit in layer.modules():
            if type(unit).__name__=='Qwen2RMSNorm':unit.forward=MethodType(rms_forward,unit)
        self.inner=layer.eval()
        self.weights={k:t.detach().pin_memory() for k,t in layer.named_parameters()}
        self.inner.to_empty(device='meta')
    def forward(self,x,*args,**kwargs):
        weights={k:t.to(x.device,non_blocking=True) for k,t in self.weights.items()}
        return torch.func.functional_call(self.inner,weights,(x,*args),kwargs)

class ReviewModel(joint.NativeJoint):
    def __init__(self,path,labels,resident_layers=0):
        nn.Module.__init__(self)
        self.labels=labels
        self.places=[0]*36
        self.event_prior=5.
        self.rune=labels[1].index('纹章')
        self.player=labels[1].index('人物脚点')
        self.base=base=joint.mg.Joint(restore=True)
        base.lm_head=nn.Identity();base.bits=nn.Identity()
        layers=base.layers
        base.layers=nn.ModuleList()
        snap=torch.load(path/'io-vision-readouts.pt',weights_only=True,map_location='cpu',mmap=True)
        base.load_state_dict({k.removeprefix('base.'):v for k,v in snap.items() if k.startswith('base.')},assign=True,strict=True)
        for unit in base.modules():
            if type(unit).__name__=='Qwen2RMSNorm':unit.forward=MethodType(rms_forward,unit)
        for block in base.vision.blocks:
            block.attn.forward=MethodType(Qwen2_5_VLVisionFlashAttention2.forward,block.attn)
        compact_linears(base.vision)
        words=base.words;base.words=nn.Identity();base.to('cuda:0');base.words=words
        # The checkpoint supplies every retained readout weight. Only dimensions are needed here.
        with torch.device('meta'):
            last=layers[-1]
            native=dict(mlp=last.mlp.state_dict(),scale=last.post_attention_layernorm.weight,
                        outscale=base.unnorm.weight.to('meta'))
            self.aux=Grounded(native,*map(len,labels))
        for name in ('scale','outscale','up_proj','gate_proj','down_proj'):delattr(self.aux,name)
        self.aux.load_state_dict({k.removeprefix('aux.'):v for k,v in snap.items() if k.startswith('aux.')},strict=True,assign=True)
        self.aux.cuda(0)
        for i,layer in enumerate(layers):
            state=torch.load(path/f'layer-{i:02d}.pt',weights_only=True,map_location='cpu',mmap=True)
            if i < resident_layers:
                layer.load_state_dict(state,strict=True,assign=True)
                compact_linears(layer)
                for unit in layer.modules():
                    if type(unit).__name__=='Qwen2RMSNorm':unit.forward=MethodType(rms_forward,unit)
                base.layers.append(layer.cuda(0))
            else:
                base.layers.append(StreamLayer(layer,state))
        self.eval()

def selected_pairs(rows):
    byid={r['id']:r for r in rows}
    groups=defaultdict(list)
    eligible=defaultdict(list)
    for row in rows:
        if row['kind']!='recorded' or row['source']['frame']>32:continue
        e=row['source'];x=row['input']
        groups[e['episode'].rsplit('-r',1)[0],e['frame'],x['image'],phrases(x)].append(row)
    def events(r):return [set(e['name'] for e in a['events']) for a in r['target']['actions']]
    for (_,frame,_,_),rs in sorted(groups.items()):
        rs=sorted(rs,key=lambda r:r['id'])
        if len(rs)!=2 or rs[0]['input']['rule']==rs[1]['input']['rule'] or events(rs[0])==events(rs[1]):continue
        nxt=[byid[r['source']['episode']+f'-f{frame+8:02d}'] for r in rs]
        if phrases(nxt[0]['input'])!=phrases(nxt[1]['input']):continue
        eligible[rs[0]['game']].append(list(zip(rs,nxt)))
    return {g:random.Random(421).choice(eligible[g]) for g in GAMES}

def render_block(net,codec,row,observed,first320,seed,*,noise=None,history_frames=None):
    hold=codec.encode(np.repeat(first320[None],9,0)).half().to(device='cuda:0',dtype=torch.bfloat16)
    if noise is None:
        generator=torch.Generator(device='cuda:0').manual_seed(seed)
        noise=torch.randn(hold[1:].shape,device='cuda:0',generator=generator)
    elif noise.shape!=hold[1:].shape:
        raise ValueError('Expected one noise slice per action with the same dimensions as the encoded hold.')
    start=hold[1:].float()+.3*noise
    x=start
    known=None
    if history_frames is not None:
        if history_frames.shape!=(5,*first320.shape) or not np.array_equal(history_frames[0],first320):
            raise ValueError('The known first action must start at the block observation and contain four following frames.')
        known=codec.encode(history_frames)[1:].to(device='cuda:0',dtype=torch.float32)
        if known.shape!=start[:1].shape:
            raise ValueError('Expected one encoded first action.')
    image=torch.from_numpy(np.ascontiguousarray(observed)).to('cuda:0')
    for t in (1.,.75,.5,.25):
        if known is not None:
            # Match the training noise level of the already emitted first action at each flow step.
            x=torch.cat((torch.lerp(known,start[:1],t),x[1:]))
        v,*_=joint.call(net,row,image,hold,x,x.new_tensor(t))
        x=x-.25*v
    if known is not None:
        x=torch.cat((known,x[1:]))
    return codec.decode(torch.cat((hold[:1],x)).to(codec.device))[1:]

def encode(path,frames):
    frames=np.ascontiguousarray(frames,dtype=np.uint8)
    h,w=frames.shape[1:3]
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','4','-i','-',
                    '-c:v','libx264','-threads','1','-preset','fast','-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],input=frames.tobytes(),check=True)

def truth16(reader,seq):
    a,b=[reader.frames(r) for r in seq];assert np.array_equal(a[-1],b[0])
    return a[0],np.concatenate((a[1:],b[1:]))

def review_frames(game,pair,gt,pred,step):
    large=ImageFont.truetype(FONT,22);small=ImageFont.truetype(FONT,18)
    frames=[]
    commands=phrases(pair[0][0]['input'])+phrases(pair[0][1]['input'])
    for i in range(16):
        im=Image.new('RGB',(680,786),(23,25,30));d=ImageDraw.Draw(im)
        d.text((12,5),f"{GAMES[game]}  |  第 {step} 步  |  动作 {1+i//4}/4   {commands[i//4]}",font=large,fill='white')
        d.text((134,40),'真值录像',font=small,fill=(244,235,200));d.text((450,40),'UMM 生成',font=small,fill=(161,215,255))
        for j in range(2):
            top=68+j*353
            d.text((16,top),f"规则 {'AB'[j]}  {RULES[game][j]}",font=small,fill='white')
            im.paste(Image.fromarray(gt[j][i]),(12,top+26));im.paste(Image.fromarray(pred[j][i]),(348,top+26))
        frames.append(np.asarray(im))
    return np.stack(frames)

def scores(gt,pred,span):
    y=[f[span].astype('float32') for f in gt];mask=np.abs(y[0]-y[1]).max(-1)>25
    if mask.sum()<24:
        return [dict(own=None,other=None,hit=None,differing_pixels=int(mask.sum())) for _ in range(2)]
    out=[]
    for j in range(2):
        f=pred[j][span].astype('float32');d=[float(np.abs(f-z)[mask].mean()) for z in y]
        out.append(dict(own=d[j],other=d[1-j],hit=d[j]<d[1-j],differing_pixels=int(mask.sum())))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('step',type=int);ap.add_argument('--branch',default='joint-paired');args=ap.parse_args();step=args.step
    cuda=lambda i:torch.device('cuda:0')
    joint.cuda=cuda
    torch.set_num_threads(3);cv2.setNumThreads(1)
    for i,gib in ((0,3.4),(1,3.7)):
        torch.cuda.set_per_process_memory_fraction(gib*1024**3/torch.cuda.get_device_properties(i).total_memory,i)
    path=OUTDIR/args.branch/'checkpoints'/f'step-{step:06d}';assert (path/'ready.json').is_file()
    dest=PROJECT/'outputs/media'/f'六游戏UMM联训_{step}步_正式测试4秒';
    if args.branch!='joint-paired':dest=dest.with_name(dest.name+'_'+args.branch)
    dest.mkdir(parents=True,exist_ok=True)
    raw=dest/'逐条录像';raw.mkdir(exist_ok=True)
    allpairs=selected_pairs(readrows('test'))
    assert len(allpairs)==6
    # Selection is sealed before loading or running the checkpoint.
    selection={g:[[r['id'] for r in seq] for seq in pair] for g,pair in allpairs.items()}
    (dest/'抽样清单.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2))
    labels=vocab(readrows('train'))
    net=ReviewModel(path,labels)
    reader=Video.__new__(Video);reader.episodes={r['id']:r for r in map(json.loads,(joint.RAW/'dataset-v2/episodes.jsonl').open())}
    if json.loads((path.parent.parent/'config.json').read_text()).get('recorded_player_path'):
        net.trajectory_episodes=reader.episodes
    codec=Codec(torch.device('cuda:1'));codec.vae.model.requires_grad_(False).eval()
    # Reproduce the first native validation pair member before scoring test clips.
    refrow=joint.val_cases()[0][0];real=reader.frames(refrow)
    from native_features import IMAGES
    with Image.open(IMAGES/refrow['input']['image']) as f:refimg=np.asarray(f.convert('RGB')).copy()
    refout=render_block(net,codec,refrow,refimg,real[0],5119)
    counterpart=reader.frames(joint.val_cases()[0][1]);mask=np.abs(real[1:].astype('float32')-counterpart[1:].astype('float32')).max(-1)>25
    reference=next(z for z in json.loads((path.parent.parent/f'val-{step:06d}/metrics.json').read_text())['cases'] if z['id']==refrow['id'])
    delta=abs(float(np.abs(refout.astype('float32')-real[1:].astype('float32'))[mask].mean())-reference['own_mae'])
    print('validation parity',refrow['id'],delta,flush=True)
    if delta>.12:raise ValueError(('inference mismatch',delta))
    report=dict(step=step,selection_seed=421,init_noise_seed=[5119,5120],duration_sec=4,validation_parity_abs_mae_delta=delta,cases={})
    receipt=dest/'样例评分.json'
    if receipt.is_file():
        saved=json.loads(receipt.read_text())
        if any(saved[k]!=report[k] for k in ('step','selection_seed','init_noise_seed','duration_sec')):
            raise ValueError('Existing case settings differ')
        report['cases']=saved['cases']
    for game,pair in allpairs.items():
        if game in report['cases']:
            done=report['cases'][game]
            if [r['ids'] for r in done['rules']]!=selection[game]:raise ValueError('Existing source IDs differ')
            if (dest/done['file']).is_file() and all((raw/(seq[0]['id']+'_'+s+'.mp4')).is_file() for seq in pair for s in ('GT','UMM')):
                continue
        gt=[];pred=[];rows=[]
        for j,seq in enumerate(pair):
            start,truth=truth16(reader,seq)
            with Image.open(WORK/seq[0]['input']['image']) as im:obs=np.asarray(im.convert('RGB')).copy()
            assert np.abs(cv2.resize(obs,(320,320),interpolation=cv2.INTER_CUBIC).astype('int16')-start.astype('int16')).max()==0
            first=render_block(net,codec,seq[0],obs,start,5119)
            last=cv2.resize(first[-1],(256,256),interpolation=cv2.INTER_CUBIC)
            second=render_block(net,codec,seq[1],last,first[-1],5120)
            movie=np.concatenate((first,second));assert movie.shape==truth.shape==(16,320,320,3)
            gt.append(truth);pred.append(movie)
            for label,frames in [('GT',truth),('UMM',movie)]:encode(raw/(seq[0]['id']+'_'+label+'.mp4'),frames)
            rows.append(dict(ids=[r['id'] for r in seq],rule=seq[0]['input']['rule'],
                             actions=list(phrases(seq[0]['input'])+phrases(seq[1]['input'])),
                             events=[[e['name'] for e in a['events']] for r in seq for a in r['target']['actions']]))
        filename=f"{GAMES[game]}_两条规则_GT与生成.mp4"
        encode(dest/filename,review_frames(game,pair,gt,pred,step))
        report['cases'][game]=dict(file=filename,rules=rows,block1=scores(gt,pred,slice(0,8)),rollout=scores(gt,pred,slice(None)))
        print(game,report['cases'][game]['rollout'],flush=True)
        joint.jsonout(report,receipt)
    print('complete',dest,flush=True)

if __name__=='__main__':
    with torch.inference_mode():main()
