"""Label the exact four matched rule/action rollouts for validation layout 004 in each game."""
import argparse
from runtime_paths import MEDIA
import json
from pathlib import Path

import numpy as np

from check_bell_guard import video
from native_features import phrases
from simple_event_data import RUN
from six_game_review_media import encode, labeled_frames
from test_video_review import GAMES


def export(step):
    root=RUN/f'audit-{step:06d}/six-game-trigger-vs-wait'
    summary=json.loads((root/'summary.json').read_text())['val']
    assert set(summary)==set(GAMES)
    dest=MEDIA/f'six-games-action-{step}'
    dest.mkdir(exist_ok=True,parents=True)
    reel=[]
    for game in summary:
        group=f'{game}-val-004'
        record=json.loads((root/'val'/(group+'.json')).read_text())
        assert record['calibrated']
        clips=[]
        for arm,label in [('trigger','执行触发动作'),('wait','触发那一拍改为等待')]:
            title=f"{GAMES[game]}   验证 004    {label}    {step:,} 步"
            raw=video(root/'val'/(group+'-'+arm+'.mp4'))
            commands=phrases(dict(actions=record['commands'][arm]))
            clips.append(labeled_frames(game,title,raw,commands))
        frames=np.concatenate(clips)
        encode(dest/(group+'.mp4'),frames);reel.append(frames)
    encode(dest/'six-games-action-004.mp4',np.concatenate(reel))
    print(dest,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    export(parser.parse_args().step)
