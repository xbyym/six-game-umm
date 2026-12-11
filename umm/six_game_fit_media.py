"""Share the exact training examples used for the six-game memorization check."""
import argparse
from runtime_paths import MEDIA
import json
import zipfile
from pathlib import Path

import numpy as np

from check_bell_guard import video
from native_features import phrases
from simple_event_data import RUN, Recordings
from six_game_review_media import encode, labeled_frames
from test_video_review import GAMES


def export(step):
    root = RUN / f'audit-{step:06d}'
    score_file = root / 'replayed-training-events.json'
    scores = json.loads(score_file.read_text())
    rows = {r['id']: r for r in Recordings(None).splits['train']}
    dest = MEDIA / f'six-games-fit-{step}'
    dest.mkdir(parents=True, exist_ok=True)
    reel = []
    archive = dest / 'all-18-replayed-pairs.zip'
    part = archive.with_suffix('.partial')
    with zipfile.ZipFile(part, 'w') as z:
        z.write(score_file, score_file.name)
        for game in ('ferry', 'freight', 'garden', 'marsh', 'cloister', 'ruins'):
            for index, rec in enumerate(scores[game]['records']):
                key = rec['id']
                row = rows[key]
                raw = video(root / 'train-fit' / (key + '.mp4'))
                commands = phrases(row['input'])
                if game == 'cloister':
                    source = row['source']
                    response = source['episode'] + f"-f{source['frame']+8:02d}"
                    raw = np.concatenate([raw, video(root / 'train-response' / (response + '.mp4'))])
                    commands += phrases(rows[response]['input'])
                title = f"{GAMES[game]}   重复训练布局 {row['group'].split('-')[-1]}    UMM {step:,} 步"
                def note(frame):
                    if game == 'cloister' and frame >= 8:
                        return '    从实录帧重新开始'
                    return ''
                frames = labeled_frames(game, title, raw, commands, note)
                movie = dest / (key + '.mp4')
                encode(movie, frames)
                z.write(movie, movie.name)
                if index == 0:
                    reel.append(frames)
    with zipfile.ZipFile(part) as z:
        assert len(z.namelist()) == 19 and z.testzip() is None
    part.replace(archive)
    assert len(reel) == 6
    encode(dest / 'six-games-replayed.mp4', np.concatenate(reel))
    print(dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int)
    export(parser.parse_args().step)
