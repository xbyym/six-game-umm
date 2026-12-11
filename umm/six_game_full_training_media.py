"""Publish the 48 original training layouts per game and explicit passing/failing case examples."""
import argparse
from runtime_paths import MEDIA
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from check_bell_guard import video
from native_features import phrases
from simple_event_data import RUN, Recordings
from six_game_review_media import encode, labeled_frames
from test_video_review import GAMES


def publish(step, expanded=False):
    split='expanded-training' if expanded else 'full-training'
    title_split='扩充训练' if expanded else '训练'
    root=RUN/f'audit-{step:06d}'/f'six-game-{split}'
    scores=json.loads((root/'train/scores.json').read_text())
    persisted=json.loads((root/'train/persistence.json').read_text())
    rows={r['id']:r for r in Recordings(None).splits['train']}
    dest=MEDIA/f'six-games-{split}-{step}'
    dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'all-288-training-layouts.zip'
    part=archive.with_suffix('.partial')
    reel=[]
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(part,'w') as z:
        for game,score in scores.items():
            assert score['total']==48
            flags={c['id']:c['both'] for c in score['records']}
            if game in persisted:flags={c['id']:c['both_times'] for c in persisted[game]['cases']}
            examples=[next((key for key,passed in flags.items() if passed==expected),None) for expected in (True,False)]
            clips={}
            for key,passed in flags.items():
                r=rows[key];src=r['source']
                nxt=rows[src['episode']+f"-f{src['frame']+8:02d}"]
                actions=phrases(r['input'])+phrases(nxt['input'])
                status='两条规则均通过' if passed else '未通过'
                title=f"{GAMES[game]}   {title_split}布局 {r['group'].split('-')[-1]}    {status}    {step:,} 步"
                frames=labeled_frames(game,title,video(root/'train'/(key+'.mp4')),actions)
                name=r['group']+'.mp4'
                path=dest/name if key in examples else Path(tmp)/name
                encode(path,frames);z.write(path,name)
                if key in examples:clips[key]=frames
                else:path.unlink()
            reel.extend(clips[k] for k in examples if k is not None)
        z.write(root/'selection.json','selection.json')
        for name in ('scores.json','persistence.json'):
            z.write(root/'train'/name,name)
    with zipfile.ZipFile(part) as z:
        assert z.testzip() is None and len(z.namelist())==291
    part.replace(archive)
    encode(dest/'six-games-training-examples.mp4',np.concatenate(reel))
    print(dest,len(reel),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    parser.add_argument('--expanded',action='store_true',help='Use the 48 added training layouts per game.')
    args=parser.parse_args()
    publish(args.step,args.expanded)
