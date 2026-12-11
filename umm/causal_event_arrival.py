"""Check the player at the start of the trigger action in complete generated episodes."""
import argparse
from runtime_paths import MEDIA
import json
from pathlib import Path

import cv2
import numpy as np

from causal_event_train import OUTPUT
from check_bell_guard import video
from native_features import phrases
from simple_event_data import RAW
from six_game_boundary_review import outcomes
from six_game_player_movement import distance, nearby_match, render
from six_game_review_media import encode, labeled_frames
from test_video_review import GAMES
from train_understanding import jsonout


def check_position(frame, recorded, present, absent):
    mask=distance(present,absent).max(-1)>25
    assert mask.sum()>=12
    y,x=np.nonzero(mask)
    shift=24 if x.max()+24<present.shape[1] else -24
    shifted=absent.copy()
    shifted[y,x+shift]=present[y,x]
    controls=[nearby_match(image,present,absent,mask) for image in (recorded,absent,shifted)]
    return dict(calibrated=controls==[True,False,False],controls=controls,
                near_recorded_position=nearby_match(frame,present,absent,mask))


def mark(tile,xy):
    x,y=np.rint(np.asarray(xy)*256).astype(int)
    for side in (-1,1):
        p=x+side*13
        cv2.line(tile,(p,y+5),(p-side*5,y+5),(64,242,250),1)
        cv2.line(tile,(p,y+5),(p,y-1),(64,242,250),1)


def inspect(step,heldout):
    root=OUTPUT/f'audit-{step:06d}'/('six-game-events' if heldout=='test' else 'six-game-validation')
    selection=json.loads((root/'full-episode-scores/selection.json').read_text())
    episodes={r['id']:r for r in map(json.loads,(RAW/'episodes.jsonl').open())}
    report={};reel=[]
    for split,by_game in selection.items():
        full_flags=outcomes(root/'full-episode-scores'/split)
        short_flags=outcomes(root/split)
        report[split]={}
        for game,keys in by_game.items():
            report[split][game]=[]
            for key in keys:
                episode=key.rsplit('-f',1)[0]
                pair=[episodes[episode.rsplit('-r',1)[0]+f'-r{j}'] for j in (0,1)]
                layout=json.loads((RAW/'groups'/pair[0]['group']/'spec.json').read_text())['layout']
                full=video(root/('full-episode-'+split)/(key+'.mp4'))
                assert full.shape==(48,512,512,3)
                first=[next(p['frame'] for p in ep['pulses'] if p['column']==0) for ep in pair]
                assert first[0]==first[1] and all(a==b for a,b in zip(pair[0]['actions'],pair[1]['actions']))
                start=4*((first[0]-1)//4)
                begin=max(0,start-4)
                end=min(begin+16,len(full))
                panels=full[begin:end].copy()
                checks=[]
                for j in (0,1):
                    gt,empty,_=render(game,layout,j)
                    recorded,generated=np.split(full[:,256*j:256*(j+1)],2,axis=2)
                    observed=recorded[start-1] if start else gt[0]
                    pred=generated[start-1] if start else observed
                    checks.append(check_position(pred,observed,gt[start],empty[start]))
                    if split==heldout and '-004-' in key:
                        for n,tile in enumerate(panels):
                            for c in (0,1):
                                mark(tile[j*256:(j+1)*256,c*256:(c+1)*256],pair[j]['observed_xy'][begin+n+1])
                report[split][game].append(dict(id=key,trigger_action=1+start//4,primary_frame=first[0],
                    starts_with_trigger=start==0,arms=checks,full_video=full_flags[game][key],short_video=short_flags[game][key]))
                if split==heldout and '-004-' in key:
                    commands=phrases({'actions':pair[0]['actions'][begin//4:end//4]})
                    title=f"{GAMES[game]}   完整生成截取   布局 004   {step:,} 步"
                    reel.append(labeled_frames(game,title,panels,commands,
                        note=lambda i:'   触发动作' if begin//4+i//4==start//4 else '   青框为实录脚点',model_name='因果 UMM'))
    jsonout(report,root/'full-episode-scores/trigger-action-arrival.json')
    assert len(reel)==6
    dest=MEDIA/f'six-games-causal-{step}-{heldout}'
    dest.mkdir(exist_ok=True,parents=True)
    encode(dest/'six-games-trigger-and-player.mp4',np.concatenate(reel))
    for split,groups in report.items():
        print(split,{g:[(all(a['calibrated'] and a['near_recorded_position'] for a in c['arms']),c['full_video'])
                         for c in cases] for g,cases in groups.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    parser.add_argument('--heldout',choices=('val','test'),default='test')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    inspect(args.step,args.heldout)
