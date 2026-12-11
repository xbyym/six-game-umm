"""Matched four-second rollouts around the primary event on eight layouts per game and split."""
import argparse
import fcntl
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import joint
from simple_event_audit import write_movie
from simple_event_data import RUN, Recordings
from test_video_review import GAMES, ReviewModel, render_block

PRIMARY = {'ferry':'升旗','freight':'启动磁铁','garden':'转动水阀','marsh':'踏入水涡','cloister':'放出铃铛','ruins':'踩中纹章'}


def wait_for_review_lock(file):
    while True:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            time.sleep(5)


def select(data, split, replay_groups, count=8):
    rows = data.splits[split]
    selected = {}
    for game, event in PRIMARY.items():
        route = '-route1-' if game in ('ruins','marsh') else '-full-'
        groups = {}
        for r in rows:
            if r['game']!=game or route not in r['id'] or '-r0-' not in r['id'] or '-extra-' in r['id']:
                continue
            if split=='train' and r['group'] in replay_groups:
                continue
            if any(e['name']==event for a in r['target']['actions'] for e in a['events']):
                assert r['group'] not in groups
                groups[r['group']] = r
        available = sorted(groups)
        if split in ('val','test'):
            assert len(available)==8, (game,len(available))
        assert len(available)>=count, (game, len(available), count)
        selected[game] = [groups[k]['id'] for k in available[:count]]
    return selected


def movie(net,codec,row,following,first):
    anchor = cv2.resize(first,(320,320),interpolation=cv2.INTER_CUBIC)
    initial = render_block(net,codec,row,first,anchor,5119)
    last = cv2.resize(initial[-1],(256,256),interpolation=cv2.INTER_CUBIC)
    second = render_block(net,codec,following,last,initial[-1],5120)
    return np.stack([cv2.resize(f,(256,256),interpolation=cv2.INTER_AREA) for f in np.concatenate((initial,second))])


def review_destination(step, heldout, full_train, event_prior):
    target = 'six-game-events' if heldout=='test' else 'six-game-validation'
    folder_name = 'six-game-full-training' if full_train else target
    suffix = ''
    if event_prior is not None:
        if not np.isfinite(event_prior):
            raise ValueError('The event-token attention bias must be finite.')
        suffix = f'-event-bias-{event_prior:g}'
    return RUN/f'audit-{step:06d}'/(folder_name + suffix), suffix


@torch.inference_mode()
def run(step, heldout, full_train=False, event_prior=None):
    root = RUN/f'audit-{step:06d}'
    assert (root/'summary.json').is_file()
    dest,suffix = review_destination(step,heldout,full_train,event_prior)
    dest.mkdir(exist_ok=True)
    joint.cuda = lambda _:torch.device('cuda:0')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    for i,gb in enumerate((3.4,3.7)):
        torch.cuda.set_per_process_memory_fraction(gb*2**30/torch.cuda.get_device_properties(i).total_memory,i)
    data=Recordings(None)
    replay_ids=set(json.loads((RUN/'config.json').read_text())['fit_ids'])
    replay_groups={r['group'] for r in data.splits['train'] if r['id'] in replay_ids}
    if full_train:
        selections={'train':select(data,'train',set(),48)}
    else:
        selections={s:select(data,s,replay_groups) for s in ('train',heldout)}
    manifest=dest/'selection.json'
    if manifest.is_file():assert json.loads(manifest.read_text())==selections
    else:joint.jsonout(selections,manifest)
    net=ReviewModel(RUN/'checkpoints'/f'step-{step:06d}',data.labels)
    if event_prior is not None:
        net.event_prior = event_prior
    codec=joint.Codec(torch.device('cuda:1'))
    codec.vae.model.requires_grad_(False).eval()
    for split,selection in selections.items():
        rows={r['id']:r for r in data.splits[split]}
        folder=dest/split;folder.mkdir(exist_ok=True)
        prior_name = 'six-game-validation' if heldout=='test' or full_train else 'six-game-events'
        prior=root/(prior_name + suffix)
        if full_train and not (prior/'train/scores.json').is_file():
            prior=root/('six-game-events' + suffix)
        known={}
        if split=='train' and (prior/'train/scores.json').is_file():
            # Same weights, event bias, training row, actions and noise across held-out splits.
            known=json.loads((prior/'selection.json').read_text())['train']
        count=len(next(iter(selection.values())))
        assert all(len(keys)==count for keys in selection.values())
        for i in range(count):
            for game,keys in selection.items():
                key=keys[i];out=folder/(key+'.mp4')
                if out.is_file():continue
                if key in known.get(game,[]) and (prior/split/out.name).is_file():
                    out.symlink_to((prior/split/out.name).resolve())
                    continue
                cached=root/f'all-bell-{split}'/out.name
                if event_prior is None and game=='cloister' and cached.is_file():
                    out.symlink_to(cached.resolve())
                    continue
                clips=[]
                for mode in (0,1):
                    row=rows[key.replace('-r0-',f'-r{mode}-')]
                    src=row['source']
                    next_row=rows[src['episode']+f"-f{src['frame']+8:02d}"]
                    a,b=data.frames(row),data.frames(next_row)
                    assert np.array_equal(a[-1],b[0])
                    commands=row['input']['actions']+next_row['input']['actions']
                    if mode==0:first,actions=a[0],commands
                    else:assert np.array_equal(a[0],first) and actions==commands
                    pred=movie(net,codec,row,next_row,a[0])
                    clips.append((np.concatenate((a[1:],b[1:])),pred))
                part=out.with_suffix('.tmp.mp4')
                write_movie(part,clips);part.replace(out)
            print(split,i+1,'layouts per game',flush=True)
        from six_game_event_scores import score_split, score_persistence
        score_split(dest,split)
        score_persistence(dest,split)
    print(dest,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',type=int)
    parser.add_argument('--heldout',choices=('val','test'),default='test')
    parser.add_argument('--full-train',action='store_true',help='Evaluate all 48 original training layouts per game.')
    parser.add_argument('--event-prior', type=float, help='Override only the video attention bias on event tokens for this comparison.')
    args=parser.parse_args()
    dest,_=review_destination(args.step,args.heldout,args.full_train,args.event_prior)
    dest.mkdir(exist_ok=True)
    splits=('train',) if args.full_train else ('train',args.heldout)
    with (dest/'.review.lock').open('a') as lock:
        wait_for_review_lock(lock)
        if not all((dest/split/'persistence.json').is_file() for split in splits):
            run(args.step,args.heldout,args.full_train,args.event_prior)
