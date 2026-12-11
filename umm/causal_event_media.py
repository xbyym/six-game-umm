"""Publish matched 14k-parent versus causal rollouts and complete six-block movies."""
import argparse
from runtime_paths import MEDIA
import json
from pathlib import Path

import numpy as np
from causal_event_train import OUTPUT
from check_bell_guard import video
from native_features import phrases
from simple_event_data import RUN, Recordings
from six_game_boundary_review import outcomes
from six_game_review_media import encode, export, labeled_frames
from six_game_validation_media import comparison_frames
from test_video_review import GAMES
from train_understanding import jsonout


def paired_changes(native, root, step, split, rows, destination):
    ordered=json.loads((root/'selection.json').read_text())
    assert ordered==json.loads((native/'selection.json').read_text())
    comparisons={'parent':native}
    initial=OUTPUT/'audit-014000/six-game-events'
    if split=='test' and root.resolve()!=initial.resolve():
        assert ordered==json.loads((initial/'selection.json').read_text())
        comparisons['causal_before_updates']=initial
    changes={}
    reel=[]
    for stage in ('train',split):
        current=outcomes(root/stage)
        changes[stage]={}
        for baseline,reference in comparisons.items():
            other=outcomes(reference/stage)
            per_game={}
            for game,keys in ordered[stage].items():
                assert set(keys)==other[game].keys()==current[game].keys()
                gained=[k for k in keys if current[game][k] and not other[game][k]]
                lost=[k for k in keys if other[game][k] and not current[game][k]]
                before=sum(other[game].values())
                after=sum(current[game].values())
                assert after-before==len(gained)-len(lost)
                per_game[game]=dict(total=len(keys),before=before,after=after,gained=gained,lost=lost)
                if stage!=split or baseline!='parent':
                    continue
                chosen=gained[:1]+lost[:1] or [next(k for k in keys if '-004-' in k)]
                for key in chosen:
                    row=rows[key];src=row['source']
                    later=rows[src['episode']+f"-f{src['frame']+8:02d}"]
                    actions=phrases(row['input'])+phrases(later['input'])
                    labels=('游戏录像','原版 14,000 · '+('通过' if other[game][key] else '失败'),
                            f'因果 {step:,} · '+('通过' if current[game][key] else '失败'))
                    clips=[video(folder/stage/(key+'.mp4')) for folder in (reference,root)]
                    reel.append(comparison_frames(game,row,actions,*clips,lambda _:labels))
            changes[stage][baseline]=per_game
    jsonout(changes,root/'matched-changes.json')
    encode(destination/'six-games-changed-layouts.mp4',np.concatenate(reel))


def publish(step, split):
    name='six-game-events' if split=='test' else 'six-game-validation'
    root=OUTPUT/f'audit-{step:06d}'/name
    native=RUN/'audit-014000'/name
    selection=json.loads((root/'selection.json').read_text())
    assert selection==json.loads((native/'selection.json').read_text())
    dest=MEDIA/f'six-games-causal-{step}-{split}'
    dest.mkdir(exist_ok=True,parents=True)
    old,new=[outcomes(folder/split) for folder in (native,root)]
    export(step,run=OUTPUT,model_name='因果 UMM',destination=dest,heldout=split)
    rows={r['id']:r for r in Recordings(None).splits[split]}
    reel=[]
    for game,keys in selection[split].items():
        key=next(k for k in keys if '-004-' in k)
        r=rows[key];ep=r['source']['episode'];f=r['source']['frame']
        actions=phrases(r['input'])+phrases(rows[ep+f'-f{f+8:02d}']['input'])
        labels=('游戏录像','原版 14,000 · '+('通过' if old[game][key] else '失败'),
                f'因果 {step:,} · '+('通过' if new[game][key] else '失败'))
        clips=[video(folder/split/(key+'.mp4')) for folder in (native,root)]
        reel.append(comparison_frames(game,r,actions,*clips,lambda _:labels))
        long=root/('full-episode-'+split)/(key+'.mp4')
        if long.is_file():
            commands=sum((list(phrases(rows[ep+f'-f{t:02d}']['input'])) for t in range(0,48,8)),[])
            labeled=labeled_frames(game,f'{GAMES[game]}   布局 004   完整 12 秒   因果 {step:,} 步',
                                   video(long),commands,model_name='因果 UMM')
            encode(dest/f'{game}-full-episode.mp4',labeled)
    encode(dest/'six-games-parent-vs-causal.mp4',np.concatenate(reel))
    if step>14000:
        paired_changes(native,root,step,split,rows,dest)
    print(dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int)
    p.add_argument('--split',default='test',choices=('val','test'))
    args=p.parse_args()
    publish(args.step,args.split)
