"""Show the measured six-game intervention with the second segment explicitly labeled."""
import argparse
from runtime_paths import MEDIA
import json
from pathlib import Path

import numpy as np

from check_bell_guard import video
from native_features import phrases
from simple_event_data import RUN, Recordings
from six_game_review_media import encode
from six_game_validation_media import comparison_frames


def export(step):
    root=RUN/f'audit-{step:06d}'
    original=root/'six-game-validation'
    experiment=root/'six-game-recorded-boundary'
    selected=json.loads((experiment/'selection.json').read_text())['val']
    assert 'val' in json.loads((experiment/'with-frozen-control.json').read_text())
    dest=MEDIA/f'six-games-boundary-{step}'
    dest.mkdir(parents=True,exist_ok=True)
    rows={r['id']:r for r in Recordings(None).splits['val']}
    reel=[]
    def labels(i):
        return ('游戏录像','连续生成','同一段生成' if i<8 else '从第 2 秒实录帧接着生成')
    for game,keys in selected.items():
        for key in keys:
            r=rows[key]
            if not (r['group'].endswith('-004') or r['group']=='marsh-val-003'):
                continue
            src=r['source']
            actions=phrases(r['input'])+phrases(rows[src['episode']+f"-f{src['frame']+8:02d}"]['input'])
            before,after=[video(folder/'val'/(key+'.mp4')) for folder in (original,experiment)]
            after[:8]=before[:8]
            frames=comparison_frames(game,r,actions,before,after,labels)
            encode(dest/(r['group']+'.mp4'),frames)
            if r['group'].endswith('-004'):
                reel.append(frames)
    assert len(reel)==6
    encode(dest/'six-games-boundary-004.mp4',np.concatenate(reel))
    print(dest,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    export(parser.parse_args().step)
