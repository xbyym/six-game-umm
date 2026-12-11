"""Paired inference-only attention ablation for the causal 15k six-game checkpoint."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
from runtime_paths import OUTPUTS

MODES = ('baseline', 'event_only', 'event_with_path')


def restrict_mask(mask, bounds, mode):
    if mode == 'baseline':
        return mask
    assert mode in MODES
    blocked = [0, 1, 2, 4] + ([7, 8] if mode == 'event_only' else [])
    queries = video_rows(bounds, mask.device)[:, None]
    offset = 0
    for b in bounds:
        for group in blocked:
            mask[:, offset+b[group]:offset+b[group+1]].masked_fill_(queries, -torch.inf)
        offset += b[-1]
    return mask


def video_rows(bounds, device):
    groups = torch.zeros(sum(b[-1] for b in bounds), dtype=torch.bool, device=device)
    offset = 0
    for b in bounds:
        groups[offset+b[9]:offset+b[-1]] = True
        offset += b[-1]
    return groups


def mask_check():
    from causal_event_train import block_bias
    bounds = [[0,3,5,7,8,11,12,16,19,22,25,29], [0,2,7,9,10,13,14,18,20,22,25,28]]
    base = block_bias(bounds, 'cpu', 5., preserve_condition_encoder=True)
    for mode in MODES:
        got = restrict_mask(base.clone(), bounds, mode)
        off = 0
        for qblock, b in enumerate(bounds):
            for qg in range(11):
                j = 0
                for kb in bounds:
                    for kg in range(11):
                        sl = (slice(off+b[qg],off+b[qg+1]),slice(j+kb[kg],j+kb[kg+1]))
                        hide = mode != 'baseline' and qg>=9 and (kg in (0,1,2,4) or (mode=='event_only' and kg in (7,8)))
                        assert torch.isneginf(got[sl]).all() if hide else torch.equal(got[sl],base[sl])
                    j+=kb[-1]
            off+=b[-1]
        assert torch.isfinite(got).any(1).all()
    print('PASS: full two-block mask, all query/key groups, all three modes')


def run(args):
    import cv2
    import torch.distributed as dist
    import causal_event_train as training
    from action_rule_review import reference
    from causal_event_review import paired_clip, replay_fit, rollout
    from check_bell_guard import video
    from score_crate_and_water import measure_end
    from simple_event_data import CACHE, RAW, Recordings
    from six_game_event_scores import score_long_movies, score_persistence, score_split, write
    from train_understanding import jsonout

    rank = int(os.environ.get('LOCAL_RANK',0))
    world = int(os.environ.get('WORLD_SIZE',1))
    device = torch.device('cuda',rank)
    torch.cuda.set_device(device)
    training.joint.cuda = lambda _: device
    if world>1:dist.init_process_group('nccl',device_id=device,timeout=timedelta(hours=4))
    sync = dist.barrier if world>1 else lambda: None
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    orig = training.block_bias
    def ablated(bounds, device, event_prior, **kwargs):
        return restrict_mask(orig(bounds,device,event_prior,**kwargs),bounds,args.mode)
    training.block_bias = ablated
    from runtime_paths import SPLITS
    ckpt = training.OUTPUT/'checkpoints/step-015000'
    assert json.loads((ckpt/'ready.json').read_text())['step']==15000
    selection = json.loads((SPLITS/'test.json').read_text())
    if args.preset=='quick':
        selection = {s:{g:[k for k in keys if k.split('-')[2] in ('002','004')] for g,keys in groups.items()} for s,groups in selection.items()}
    scores = args.out / args.preset / args.mode
    scores.mkdir(parents=True,exist_ok=True)
    if rank==0:jsonout(selection,scores/'selection.json')
    split=args.phase
    if split=='test':
        assert (scores/'train/complete.json').is_file(), 'Run the matching train phase first'
        if args.long:assert (scores/'full-episode-scores/train/persistence.json').is_file()
    codec=training.joint.Codec(device)
    codec.vae.model.requires_grad_(False).eval()
    CACHE.mkdir(exist_ok=True,parents=True)
    data=Recordings(codec)
    net=training.CausalModel(ckpt,data.labels,device).eval()
    if split=='train':replay_fit(net,codec,data,scores/'fixed-train',rank,world)
    rows={r['id']:r for r in data.splits[split]}
    dest=scores/split
    dest.mkdir(exist_ok=True)
    for i,(game,keys) in enumerate(selection[split].items()):
        if i%world != rank:continue
        for key in keys:
            path=dest/(key+'.mp4')
            if not path.is_file():write(path,paired_clip(net,codec,data,rows,key))
            if args.long:
                long=scores/('full-episode-'+split)/(key+'.mp4')
                long.parent.mkdir(exist_ok=True)
                if not long.is_file():write(long,paired_clip(net,codec,data,rows,key,full_episode=True))
            group=rows[key]['group']
            if group.split('-')[-1] not in ('002','004'):continue
            folder=scores/'action-check'/split
            folder.mkdir(parents=True,exist_ok=True)
            receipt=folder/(group+'.json')
            if receipt.is_file():continue
            layout=json.loads((RAW/'groups'/group/'spec.json').read_text())['layout']
            start,t,arms,classify=reference(game,layout)
            assert start==rows[key]['source']['frame']
            changed=[i for i,(a,b) in enumerate(zip(arms['trigger',0][1],arms['wait',0][1],strict=True)) if a!=b]
            assert len(changed)==1
            pair=[]
            for n in range(2):
                block=[]
                for j in (0,1):
                    ep=key.rsplit('-r0-',1)[0]+f'-r{j}'
                    r=rows[ep+f'-f{start+8*n:02d}']
                    assert arms['trigger',j][1][2*n:2*n+2]==r['input']['actions']
                    block.append(dict(r,input=dict(r['input'],actions=arms['wait',j][1][2*n:2*n+2])))
                pair.append(block)
            obs=[data.frames(r)[0] for r in pair[0]]
            import numpy as np
            assert np.array_equal(*obs)
            assert all(np.array_equal(arms[a,j][0][0],arms['trigger',0][0][0])
                       for a in ('trigger','wait') for j in (0,1))
            rendered=rollout(net,codec,pair,obs,(5119,5120))
            wait=folder/(group+'-wait.mp4')
            write(wait,[(arms['wait',j][0][1:],rendered[j]) for j in (0,1)])
            results={}
            for label,p in [('trigger',path),('wait',wait)]:
                clip=video(p);r={'actions':arms[label,0][1]}
                if classify is not None:
                    expected=['A','B'] if label=='trigger' else ['wait','wait']
                    real=[classify(clip[t-1,j*256:(j+1)*256,:256]) for j in (0,1)]
                    assert real==expected
                    r.update(expected=expected,generated=[classify(clip[t-1,j*256:(j+1)*256,256:]) for j in (0,1)])
                if game in ('garden','freight'):
                    sites=measure_end(key,game,clip)
                    r.update(recorded_sites=sites['recorded'],generated_sites=sites['generated'])
                results[label]=r
            jsonout(dict(id=key,changed_action=changed[0]+1,scored_frame=t,**results),receipt)
    sync()
    if rank==0:
        score_split(scores,split)
        score_persistence(scores,split)
        if args.long:score_long_movies(scores,selection,split,rows)
        jsonout(dict(step=15000,mode=args.mode,preset=args.preset,split=split,full_episodes=args.long),dest/'complete.json')
    sync()
    if world>1:dist.destroy_process_group()


def report(args):
    from score_bell_and_landing_positions import evaluate as positions
    from score_crate_and_water import evaluate as crate_water
    root=args.out/args.preset/args.mode
    if args.long:root=root/'full-episode-scores'
    splits=['train'] if args.phase=='train' else ['train','test']
    positions(root,splits)
    crate_water(root,splits)
    load=lambda file:json.loads((root/file).read_text())
    for split in splits:
        objs=load('bell-and-landing-positions.json')['splits'][split]
        objs.update(load('crate-and-water-positions.json')[split])
        persisted=load(f'{split}/persistence.json')
        for g,section in load(f'{split}/scores.json').items():
            strict=persisted[g]['both_times'] if g in persisted else section['both']
            valid=[c['both'] for c in objs[g]['cases'] if c['calibrated']] if g in objs else None
            print(split,g,'strict',f"{strict}/{section['total']}",'event',
                  f"{sum(valid)}/{len(valid)}" if valid is not None else f"{strict}/{section['total']}")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check-mask',action='store_true')
    p.add_argument('--report',action='store_true')
    p.add_argument('--mode',choices=MODES,default='baseline')
    p.add_argument('--phase',choices=('train','test'),default='train')
    p.add_argument('--preset',choices=('quick','full'),default='quick')
    p.add_argument('--long',action='store_true')
    p.add_argument('--out',type=Path,default=OUTPUTS/'umm_attention_15000_2gpu')
    args=p.parse_args()
    if args.check_mask:mask_check()
    elif args.report:report(args)
    else:
        with torch.inference_mode():run(args)
