"""Continue the six-game UMM using clean completed blocks and one noisy two-action target."""
import argparse
from collections import defaultdict
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time

import cv2
import torch
import torch.distributed as dist
from torch import nn

import joint
from simple_event_data import RUN, Recordings
from simple_event_train import EventModel, save, synchronize_gradients, train_loss

PARENT = RUN/'checkpoints/step-014000'
OUTPUT = RUN.parent/'umm_causal_from14000'


def block_bias(bounds, device, event_prior, *, preserve_condition_encoder=False):
    """Both action slices denoise jointly. Clean conditioning cannot read current noisy video."""
    length = sum(b[-1] for b in bounds)
    bias = torch.full((length, (length+7)//8*8), -torch.inf, dtype=torch.bfloat16, device=device)[:,:length]
    start = 0
    for b in bounds:
        video, end = start+b[9], start+b[-1]
        if preserve_condition_encoder:
            # Reuse the 14k rule/action/observation encoder. Both video slices still read
            # both actions and each other, and every token of every completed block.
            reads=((0,), (0,1), (0,1,2), (0,1,2,3), (0,1,2,3,4), (0,1,2,3,4,5),
                   (6,), (7,), (7,8))
            for q,keys in enumerate(reads):
                for k in keys:
                    bias[start+b[q]:start+b[q+1],start+b[k]:start+b[k+1]]=0
        else:
            bias[start:video,:video] = 0
        bias[video:end,:end] = 0
        for index in (3,5):
            bias[video:end,start+b[index]] = event_prior
        start = end
    return bias


class CausalModel(EventModel):
    # Keep the trained condition encoder fixed in structure when opening the video block.
    preserve_condition_encoder=True

    def prepare_sequence(self, row, item, noisy, timepoint, history):
        blocks = []
        for i,(r,(image,hold,z)) in enumerate([*history,(row,item)]):
            now = i == len(history)
            parts = self.prepare_tokens(image,r['input']['actions'],r['input']['rule'],joint.phrases(r['input']),
                                        hold,noisy if now else z,timepoint if now else timepoint.new_zeros(()),
                                        block_frame=8*i,build_mask=False)
            blocks.append(parts)
        xs,bounds,_,positions,understanding,generation,vision = zip(*blocks)
        offsets = [0]
        for b in bounds[:-1]:
            offsets.append(offsets[-1]+b[-1])
        shifted = lambda indices:torch.cat([index+offset for index,offset in zip(indices,offsets)])
        return (torch.cat(xs),[offsets[-1]+n for n in bounds[-1]],
                block_bias(bounds,noisy.device,self.event_prior,
                           preserve_condition_encoder=self.preserve_condition_encoder),
                tuple(torch.cat(axis) for axis in zip(*positions)),
                shifted(understanding),shifted(generation),vision[-1])

    def forward(self, rows, items, noises, times, histories):
        prepared = [self.prepare_sequence(*args) for args in zip(rows,items,noises,times,histories)]
        return self.forward_prepared(prepared,noises)


class Episodes:
    def __init__(self, data, split):
        self.data = data
        self.rows = {r['id']:r for r in data.splits[split]}
        self.prefixes = {}
        self.pool = defaultdict(list)
        groups = defaultdict(dict)
        for r in self.rows.values():
            s = r['source']
            if s['frame']%8 == 0:
                assert len(r['input']['actions']) == 2
                groups[s['episode']][s['frame']] = r
        for episode,index in groups.items():
            frames = sorted(index)
            if frames != list(range(0,frames[-1]+1,8)):
                raise ValueError(f'Incomplete recorded history in {episode}')
            prefix = []
            for frame in frames:
                row = index[frame]
                self.prefixes[row['id']] = tuple(prefix)
                prefix.append(row)
                event = any(a['events'] for a in row['target']['actions'])
                self.pool[row['game'],event].append(row)
        self.games = sorted({game for game,_ in self.pool})

    def sample(self, rng, budget, replay, fixed_depth=0):
        rows = []
        used = 0
        while used < budget:
            if replay and rng.random()<.2:
                r = rng.choice(replay)
            else:
                r = rng.choice(self.pool[rng.choice(self.games),rng.random()<.7])
            depth = len(self.prefixes[r['id']])+1
            if fixed_depth and depth != fixed_depth:
                continue
            if rows and used+depth>budget:
                break
            rows.append(r)
            used+=depth
        return rows

    def history(self,row):
        return [(p,self.data.item(p)) for p in self.prefixes[row['id']]]


def optimizer(model):
    gen,sem=[],[]
    names=('base.path.','base.gennorm.','base.time_embedder.','base.vae2llm.','base.llm2vae.')
    for name,p in model.named_parameters():
        if p.requires_grad:
            (gen if 'moe_gen' in name or name.startswith(names) else sem).append(p)
    return torch.optim.Adafactor([dict(params=gen,lr=.0003),dict(params=sem,lr=.000001)],
                                 eps=(1e-20,1e-3),weight_decay=0,foreach=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--blocks',type=int,required=True,help='total two-action blocks per GPU, including history')
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--interval',type=int,default=250)
    parser.add_argument('--calibrate',action='store_true')
    parser.add_argument('--depth',type=int,default=6)
    args=parser.parse_args()
    if args.blocks<6:
        raise ValueError('A full six-block episode must fit.')
    rank=int(os.environ.get('LOCAL_RANK',0)); world=int(os.environ.get('WORLD_SIZE',1))
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    joint.cuda=lambda _:device
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if world>1:dist.init_process_group('nccl',device_id=device,timeout=timedelta(hours=2))
    known=sorted((OUTPUT/'checkpoints').glob('step-*/ready.json'))
    parent=known[-1].parent if known else PARENT
    start=json.loads((parent/'ready.json').read_text())['step']
    assert start>=14000
    data=Recordings(None)
    episodes=Episodes(data,'train')
    native=json.loads((RUN/'config.json').read_text())
    replay=[episodes.rows[k] for k in native['fit_ids']+native['guard_replay_ids'] if k in episodes.prefixes]
    assert replay
    model=CausalModel(parent,data.labels,device)
    opt=optimizer(model)
    opt.load_state_dict(torch.load(parent/'optimizer.pt',map_location=device,weights_only=True,mmap=True))
    parameters=[p for p in model.parameters() if p.requires_grad]
    if rank==0 and not args.calibrate:
        OUTPUT.mkdir(exist_ok=True)
        log=OUTPUT/'train.jsonl'
        if log.is_file():
            lines=[line for line in log.read_text().splitlines() if json.loads(line)['step']<=start]
            tmp=log.with_suffix('.partial')
            tmp.write_text(''.join(line+'\n' for line in lines))
            tmp.replace(log)
        previous=json.loads((OUTPUT/'config.json').read_text()) if (OUTPUT/'config.json').exists() else {}
        batch_history=[entry for entry in previous.get('batch_history',[]) if entry['from_step']<=start]
        if not batch_history or batch_history[-1]['blocks_per_rank']!=args.blocks:
            batch_history.append(dict(from_step=start+1,blocks_per_rank=args.blocks))
        joint.jsonout(dict(parent=str(PARENT.resolve()),start=14000,updates=args.updates,world_size=world,
                           blocks_per_rank=args.blocks,batch_history=batch_history,history='all completed blocks from episode start',
                           condition_attention='14k native condition encoder',video_attention='bidirectional within block; all previous blocks',
                           training_history='recorded clean blocks',inference_history='generated clean blocks',
                           actions_per_block=2,loss='change-weighted flow + 0.15 semantic',
                           episodes=len({r['source']['episode'] for r in episodes.rows.values()}),
                           aligned_targets=len(episodes.prefixes),fit_ids=[r['id'] for r in replay]),OUTPUT/'config.json')
    last=start+3 if args.calibrate else 14000+args.updates
    def review(step):
        from causal_event_review import evaluate
        heldout='test' if step in (14250,last) else 'val'
        name='six-game-events' if heldout=='test' else 'six-game-validation'
        if not (OUTPUT/f'audit-{step:06d}'/name/'summary.json').is_file():
            evaluate(model,data,step,heldout,rank,world,long_examples=heldout=='test')
            torch.cuda.empty_cache()
    if known and not args.calibrate:
        review(start)
    for step in range(start+1,last+1):
        rng=random.Random(231103+97*step+rank);torch.manual_seed(99181+97*step+rank)
        rows=episodes.sample(rng,args.blocks,replay,args.depth if args.calibrate else 0)
        items=[data.item(r) for r in rows]
        histories=[episodes.history(r) for r in rows]
        opt.zero_grad(set_to_none=True)
        flow,semantic=train_loss(model,rows,items,data.labels,histories=histories)
        n=flow.new_tensor(len(rows))
        if world>1:dist.all_reduce(n)
        loss=(flow+.15*semantic)*(world*len(rows)/n)
        if not torch.isfinite(loss):raise ValueError(f'nonfinite step {step}')
        loss.backward()
        if world>1:synchronize_gradients(parameters,world)
        grad=nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        opt.step()
        if args.calibrate or step==start+1 or step%10==0:
            sums=torch.tensor([flow.item()*len(rows),semantic.item()*len(rows),sum(map(len,histories))+len(rows)],device=device)
            peak=torch.tensor(torch.cuda.max_memory_reserved(device)/2**30,device=device)
            if world>1:
                dist.all_reduce(sums)
                dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            if rank==0:
                result=dict(step=step,examples=int(n.item()),blocks=int(sums[2].item()),flow=float(sums[0]/n),
                            semantic=float(sums[1]/n),grad=float(grad),peak_reserved_GiB=float(peak),time=time.time())
                print(json.dumps(result),flush=True)
                if not args.calibrate:
                    with (OUTPUT/'train.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        if not args.calibrate and (step==14050 or (step-14000)%args.interval==0 or step==last):
            opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
            if rank==0:
                save(model,opt,step,local_root=OUTPUT.parent/'weights'/'causal',output_root=OUTPUT)
            if world>1:dist.barrier()
            review(step)
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
