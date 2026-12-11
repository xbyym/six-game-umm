"""Check the visible consequence of the final action in twelve-second causal rollouts."""
import argparse
from runtime_paths import MEDIA
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import joint
from causal_event_train import OUTPUT
from check_bell_guard import video
from expand_event_layouts import games
from native_features import phrases
from simple_event_data import RAW, RUN, Recordings
from six_game_boundary_review import outcomes
from six_game_codec_reference import reconstruct
from six_game_player_movement import distance, relative_match
from six_game_review_media import encode, labeled_frames
from test_video_review import GAMES
from train_understanding import jsonout


def completion(ep):
    return [p for p in ep['pulses'] if p['column']==5]


def late_action_control(game, layout, mode, frame):
    """Run the winner with only its finishing action replaced by waiting."""
    if game in ('marsh','ruins'):
        choices=[list(route) for route in layout['choices']]
        choices[0][(frame-1)//4]='wait'
        return games.navigation.episode(game,dict(layout,choices=choices),'route1',mode)
    return games.classic.episode(game,layout,'short',mode)


def review_case(game, key, root, split, rows, episodes, data, codec):
    episode_ids=[key.rsplit('-r0-',1)[0]+f'-r{j}' for j in (0,1)]
    ep=[episodes[i] for i in episode_ids]
    assert ep[0]['actions']==ep[1]['actions']
    win=[completion(e) for e in ep]
    record=dict(id=key,eligible=False)
    if sorted(map(len,win))!=[0,1]:
        return dict(record,reason='no_unique_winning_rule'),None
    winner=int(bool(win[1]))
    finish=win[winner][0]
    group=ep[winner]['group']
    layout=json.loads((RAW/'groups'/group/'spec.json').read_text())['layout']
    omitted,negative=late_action_control(game,layout,winner,finish['frame'])
    changed=[i for i,(a,b) in enumerate(zip(ep[winner]['actions'],negative['actions'],strict=True)) if a!=b]
    record.update(winning_rule=winner,completion_event=finish['name'],completion_frame=finish['frame'])
    if len(changed)!=1 or completion(negative):
        return dict(record,reason='omission_does_not_isolate_finish'),None
    action=changed[0]
    assert negative['actions'][action]['button']=='none' and negative['actions'][action]['move'] in ('wait','stay')
    assert [p['name'] for p in negative['pulses'] if p['frame']<=4*action]==[p['name'] for p in ep[winner]['pulses'] if p['frame']<=4*action]
    record['omitted_action']=action+1
    # Compare end states from the two rules and from the same rule missing its last consequential action.
    raw=[data.frames(rows[e+'-f40']) for e in episode_ids]
    nav=game in ('marsh','ruins')
    simulator=games.navigation if nav else games.classic
    gold=[]
    for j in (0,1):
        rendered,metadata=simulator.episode(game,layout,'route1' if nav else 'full',j)
        assert metadata['actions']==ep[j]['actions']
        assert [p['name'] for p in completion(metadata)]==[p['name'] for p in win[j]]
        if j==winner:
            assert np.array_equal(rendered[4*action],omitted[4*action])
        gold.append(np.asarray(rendered[-1]))
    absent=np.asarray(omitted[-1])
    success,failure=gold[winner],gold[1-winner]
    mask=(distance(success,failure).max(-1)>25)&(distance(success,absent).max(-1)>25)
    record['mask_pixels']=int(mask.sum())
    if mask.sum()<12:
        return dict(record,reason='insufficient_terminal_contrast'),None
    def classify(img):
        if relative_match(img,success,failure,mask) and relative_match(img,success,absent,mask):
            return 'completed'
        if relative_match(img,failure,success,mask):
            return 'other_rule'
        return 'unclear'
    movie=video(root/('full-episode-'+split)/(key+'.mp4'))
    assert movie.shape==(48,512,512,3)
    recorded,generated=zip(*(np.split(movie[-1,j*256:(j+1)*256],2,axis=1) for j in (0,1)))
    expected=['completed' if j==winner else 'other_rule' for j in (0,1)]
    record.update(expected=expected,recording=[classify(im) for im in recorded],omission=classify(absent))
    if (record['recording']!=expected or [classify(seq[-1]) for seq in raw]!=expected
            or record['omission']=='completed'):
        return dict(record,reason='recording_control_failed'),None
    decoded=[reconstruct(rows[e+'-f40'],frames,codec)[-1] for e,frames in zip(episode_ids,raw)]
    record['codec']=[classify(im) for im in decoded]
    if record['codec']!=expected:
        return dict(record,reason='codec_control_failed'),None
    labels=[classify(im) for im in generated]
    record.update(eligible=True,generated=labels,both=labels==expected)
    if '-004-' not in key:
        return record,None
    clips=movie[-16:].copy()
    count,_,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    for x,y,w,h,area in stats[1:count]:
        if area<5:continue
        for frame in clips[-4:]:
            for j in (0,1):
                for c in (0,1):
                    tile=frame[256*j:256*(j+1),256*c:256*(c+1)]
                    cv2.rectangle(tile,(max(0,x-3),max(0,y-3)),(min(255,x+w+2),min(255,y+h+2)),(94,228,221),1)
    return record,clips


@torch.inference_mode()
def audit(step,heldout,*,native_parent=False,qwen_run=None):
    cv2.setNumThreads(1)
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    name='six-game-events' if heldout=='test' else 'six-game-validation'
    if qwen_run is not None:
        root=qwen_run/f'audit-{step:06d}'/name
        variant,label_model='qwen','Qwen 两阶段'
    elif native_parent:
        root=RUN/f'audit-{step:06d}'/'native-full-episode-comparison'
        variant,label_model='native','原版 UMM'
    else:
        root=OUTPUT/f'audit-{step:06d}'/name
        variant,label_model='causal','因果 UMM'
    score=root/'full-episode-scores'
    selection=json.loads((score/'selection.json').read_text())
    episodes={e['id']:e for e in map(json.loads,(RAW/'episodes.jsonl').open())}
    data=Recordings(None);codec=joint.Codec(torch.device('cpu'))
    codec.vae.model.requires_grad_(False).eval()
    dest=MEDIA/f'six-games-{variant}-{step}-{heldout}'
    dest.mkdir(parents=True,exist_ok=True)
    report={};reel=[]
    for split in ('train',heldout):
        initial=outcomes(score/split)
        rows={r['id']:r for r in data.splits[split]}
        report[split]={}
        for game,keys in selection[split].items():
            records=[]
            for key in keys:
                r,clip=review_case(game,key,root,split,rows,episodes,data,codec)
                r['primary_both']=initial[game][key]
                records.append(r)
                if split==heldout and '-004-' in key:
                    if clip is None:
                        clip=video(root/('full-episode-'+split)/(key+'.mp4'))[-16:]
                        label='仅供目测'
                    else:
                        label='完成画面对齐' if r['both'] else '完成画面有误'
                    title=f'{GAMES[game]}   布局 004   最后 4 秒   {label}'
                    ep=episodes[key.rsplit('-f',1)[0]]
                    frames=labeled_frames(game,title,clip,phrases(dict(actions=ep['actions'][-4:])),model_name=label_model)
                    encode(dest/f'{game}-004-ending.mp4',frames)
                    reel.append(frames)
            valid=[r for r in records if r['eligible']]
            counts=dict(total=len(records),eligible=len(valid),primary=sum(r['primary_both'] for r in valid),
                        terminal=sum(r['both'] for r in valid),primary_and_terminal=sum(r['primary_both'] and r['both'] for r in valid))
            report[split][game]=dict(**counts,cases=records)
            print(split,game,counts,flush=True)
        jsonout(report[split],score/split/'terminal-outcomes.json')
    assert len(reel)==6
    encode(dest/'game-endings-004.mp4',np.concatenate(reel))
    jsonout(report,score/'terminal-outcomes.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int)
    p.add_argument('--heldout',choices=('test','val'),default='test')
    source=p.add_mutually_exclusive_group()
    source.add_argument('--native-parent',action='store_true')
    source.add_argument('--qwen-run',type=Path)
    a=p.parse_args()
    audit(a.step,a.heldout,native_parent=a.native_parent,qwen_run=a.qwen_run)
