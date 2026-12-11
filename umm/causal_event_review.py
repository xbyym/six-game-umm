"""Two-action autoregressive rollouts using the exact history emitted by the causal UMM."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist

import joint
from runtime_paths import SPLITS
from causal_event_train import CausalModel, OUTPUT, PARENT
from check_bell_guard import video
from simple_event_audit import mean_error
from simple_event_data import RUN, Recordings
from six_game_event_scores import score_long_movies, score_persistence, score_split, write
from train_understanding import jsonout


def sync():
    if dist.is_initialized():
        dist.barrier()


def resize(frame,size,mode):
    return cv2.resize(frame,(size,size),interpolation=mode)


@torch.inference_mode()
def rollout(model,codec,pair,observations,seeds,initial_histories=None):
    device=codec.device
    anchors=[resize(im,320,cv2.INTER_CUBIC) for im in observations]
    history=[[],[]] if initial_histories is None else [list(h) for h in initial_histories]
    frames=[[],[]]
    for rows,seed in zip(pair,seeds,strict=True):
        assert rows[0]['input']['actions']==rows[1]['input']['actions']
        holds=[codec.encode(np.repeat(anchor[None],9,axis=0)).to(torch.float16).bfloat16() for anchor in anchors]
        images=[torch.from_numpy(np.ascontiguousarray(im)).to(device) for im in observations]
        items=[(im,h,None) for im,h in zip(images,holds)]
        rng=torch.Generator(device=device).manual_seed(seed)
        noise=torch.randn(holds[0][1:].shape,generator=rng,device=device)
        x=[h[1:].float()+.3*noise for h in holds]
        for t in (1.,.75,.5,.25):
            with torch.autocast('cuda',torch.bfloat16):
                prediction=model(rows,items,x,[z.new_tensor(t) for z in x],history)
            x=[z-.25*v for z,(v,_) in zip(x,prediction)]
        for j,(r,z) in enumerate(zip(rows,x)):
            movie=codec.decode(torch.cat((holds[j][:1],z)))[1:]
            history[j].append((r,(images[j],holds[j],z)))
            anchors[j]=movie[-1]
            frames[j].append(np.stack([resize(f,256,cv2.INTER_AREA) for f in movie]))
        observations=[resize(f,256,cv2.INTER_CUBIC) for f in anchors]
    return [np.concatenate(parts) for parts in frames]


def paired_clip(model,codec,data,by_id,key,full_episode=False):
    row=by_id[key]
    start=0 if full_episode else row['source']['frame']
    block_count=6 if full_episode else 2
    pair=[]
    for i in range(block_count):
        ids=[row['source']['episode'].rsplit('-r',1)[0]+f'-r{j}-f{start+8*i:02d}' for j in (0,1)]
        pair.append([by_id[k] for k in ids])
    first=[data.frames(r)[0] for r in pair[0]]
    assert np.array_equal(*first) and pair[0][0]['input']['rule']!=pair[0][1]['input']['rule']
    generated=rollout(model,codec,pair,first,range(5119,5119+block_count))
    truth=[np.concatenate([data.frames(rows[j])[1:] for rows in pair]) for j in (0,1)]
    return list(zip(truth,generated))


def replay_fit(model,codec,data,folder,rank,world):
    cfg=json.loads((RUN/'config.json').read_text())
    by_id={r['id']:r for r in data.splits['train']}
    keys=[k for k in cfg['fit_ids'] if '-r0-' in k and by_id[k]['source']['frame']%8==0]
    folder.mkdir(exist_ok=True)
    for i,key in enumerate(keys):
        if i%world!=rank:continue
        receipt=folder/(key+'.json')
        if receipt.is_file():continue
        rows=[by_id[key.replace('-r0-',f'-r{j}-')] for j in (0,1)]
        raw=[data.frames(r) for r in rows]
        first=[movie[0] for movie in raw]
        assert np.array_equal(*first) and rows[0]['input']['actions']==rows[1]['input']['actions']
        histories=[]
        for row in rows:
            src=row['source']
            prefix=[by_id[src['episode']+f'-f{t:02d}'] for t in range(0,src['frame'],8)]
            histories.append([(r,data.item(r)) for r in prefix])
        pred=rollout(model,codec,[rows],first,[5119],histories)
        gt=[movie[1:] for movie in raw]
        mask=np.abs(gt[0].astype(np.int16)-gt[1]).max(-1)>25
        assert mask.sum()>=24
        passed=[mean_error(p,gt[j],mask)<mean_error(p,gt[1-j],mask) for j,p in enumerate(pred)]
        write(folder/(key+'.mp4'),list(zip(gt,pred)))
        same_prefix=all(torch.equal(a[1][2],b[1][2]) for a,b in zip(*histories))
        jsonout(dict(id=key,game=rows[0]['game'],history_blocks=len(histories[0]),identical_prior_latents=same_prefix,
                     both=all(passed),rules=passed),receipt)
    sync()
    if rank==0:
        records=[json.loads((folder/(k+'.json')).read_text()) for k in keys]
        jsonout(records,folder/'scores.json')
    sync()


def recorded_history_fit(model,codec,data,audit,rank,world):
    """Test each supervised block with its actual recorded boundary and entire training prefix."""
    rows={r['id']:r for r in data.splits['train']}
    reference=RUN/'review-inputs'
    for name in ('six-game-full-training','six-game-expanded-training'):
        src=reference/name
        dest=audit/(name+'-recorded-history')
        folder=dest/'train'
        folder.mkdir(parents=True,exist_ok=True)
        manifest = 'expanded-train.json' if 'expanded' in name else 'original-train.json'
        selection = json.loads((SPLITS / manifest).read_text())
        if 'expanded' in name and not (src/'recorded-episodes.json').is_file():
            raise FileNotFoundError("Run python umm/prepare_causal.py --references before causal training.")
        if rank==0:jsonout(selection,dest/'selection.json')
        for i,(game,keys) in enumerate(selection['train'].items()):
            if i%world!=rank:continue
            for key in keys:
                path=folder/(key+'.mp4')
                if path.is_file():continue
                start=rows[key]['source']['frame']
                assert start%8==0
                episodes=[rows[key.replace('-r0-',f'-r{j}-')]['source']['episode'] for j in (0,1)]
                histories=[[] for _ in episodes]
                truth=[[],[]];pred=[[],[]]
                for frame in range(0,start+16,8):
                    pair=[rows[ep+f'-f{frame:02d}'] for ep in episodes]
                    assert pair[0]['input']['actions']==pair[1]['input']['actions']
                    if frame>=start:
                        raw=[data.frames(r) for r in pair]
                        observations=[x[0] for x in raw]
                        if frame==start:assert np.array_equal(*observations)
                        estimates=rollout(model,codec,[pair],observations,[5119+(frame-start)//8],histories)
                        for j in (0,1):
                            truth[j].append(raw[j][1:]);pred[j].append(estimates[j])
                    if frame<start+8:
                        for j,r in enumerate(pair):histories[j].append((r,data.item(r)))
                write(path,[(np.concatenate(truth[j]),np.concatenate(pred[j])) for j in (0,1)])
            print('recorded-history fit',name,game,len(keys),flush=True)
        sync()
        if rank==0:
            meta=src/'recorded-episodes.json'
            episodes=json.loads(meta.read_text()) if meta.is_file() else None
            score_split(dest,'train',episodes=episodes)
            score_persistence(dest,'train',episodes=episodes)
        sync()


@torch.inference_mode()
def evaluate(model,data,step,heldout,rank,world,*,long_examples=False):
    model.eval()
    name='six-game-events' if heldout=='test' else 'six-game-validation'
    # For direct comparisons use identical row IDs for the native and causal models.
    reference=SPLITS/f'{heldout}.json'
    selection=json.loads(reference.read_text())
    root=OUTPUT/f'audit-{step:06d}'/name
    root.mkdir(exist_ok=True,parents=True)
    if rank==0:jsonout(selection,root/'selection.json')
    codec=joint.Codec(torch.device('cuda',rank))
    codec.vae.model.requires_grad_(False).eval()
    replay_fit(model,codec,data,root.parent/'train-replay',rank,world)
    if step==15000 and heldout=='test':
        recorded_history_fit(model,codec,data,root.parent,rank,world)
    long_selection={s:{g:(keys if step==15000 else [k for k in keys if '-004-' in k])
                       for g,keys in games.items()} for s,games in selection.items()}
    for split in ('train',heldout):
        folder=root/split
        folder.mkdir(exist_ok=True)
        by_id={r['id']:r for r in data.splits[split]}
        for i,(game,keys) in enumerate(selection[split].items()):
            if i%world!=rank:continue
            for key in keys:
                path=folder/(key+'.mp4')
                if not path.is_file():
                    write(path,paired_clip(model,codec,data,by_id,key))
            print(step,split,game,len(keys),flush=True)
        sync()
        if rank==0:
            score_split(root,split)
            score_persistence(root,split)
        sync()
        if long_examples or step==14050:
            long_folder=root/('full-episode-'+split)
            long_folder.mkdir(exist_ok=True)
            for i,(game,keys) in enumerate(long_selection[split].items()):
                if i%world!=rank:continue
                for key in keys:
                    path=long_folder/(key+'.mp4')
                    if not path.is_file():
                        write(path,paired_clip(model,codec,data,by_id,key,full_episode=True))
            sync()
            if rank==0:score_long_movies(root,long_selection,split,by_id)
            sync()
    if rank==0:
        summary={}
        for split in ('train',heldout):
            scores=json.loads((root/split/'scores.json').read_text())
            p=json.loads((root/split/'persistence.json').read_text())
            summary[split]={g:(p[g]['both_times'] if g in p else v['both']) for g,v in scores.items()}
        jsonout(summary,root/'summary.json')
        print(summary,flush=True)
    sync()
    model.train()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int)
    p.add_argument('--heldout',choices=('val','test'),default='test')
    p.add_argument('--long-examples',action='store_true')
    args=p.parse_args()
    rank=int(os.getenv('LOCAL_RANK',0));world=int(os.getenv('WORLD_SIZE',1))
    dev=torch.device('cuda',rank);torch.cuda.set_device(dev);joint.cuda=lambda _:dev
    cv2.setNumThreads(1);torch.set_num_threads(2)
    if world>1:dist.init_process_group('nccl',device_id=dev)
    data=Recordings(None)
    checkpoint=PARENT if args.step==14000 else OUTPUT/'checkpoints'/f'step-{args.step:06d}'
    net=CausalModel(checkpoint,data.labels,dev)
    evaluate(net,data,args.step,args.heldout,rank,world,long_examples=args.long_examples)
    if world>1:dist.destroy_process_group()
