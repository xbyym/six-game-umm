"""Check which recorded-boundary successes also pass if the remaining video is a still frame."""
import argparse
import json

from check_bell_guard import video
from simple_event_data import RUN, Recordings
from six_game_boundary_review import outcomes
from six_game_event_scores import score_persistence, score_split
from train_understanding import jsonout


def score(step):
    root = RUN / f'audit-{step:06d}'
    baseline = root / 'six-game-validation'
    dest = root / 'six-game-boundary-hold'
    selection = json.loads((baseline / 'selection.json').read_text())
    dest.mkdir(exist_ok=True)
    jsonout(selection, dest / 'selection.json')
    data = Recordings(None)
    for split in ('train', 'val'):
        (dest / split).mkdir(exist_ok=True)
        rows = {r['id']:r for r in data.splits[split]}
        def hold(path):
            movie = video(baseline / split / path.name)
            for mode in (0,1):
                row = rows[path.stem.replace('-r0-',f'-r{mode}-')]
                movie[8:,mode*256:(mode+1)*256,256:] = data.frames(row)[-1]
            return movie
        score_split(dest, split, hold)
        score_persistence(dest, split, hold)


def compare(step):
    root = RUN / f'audit-{step:06d}'
    result = {}
    for split in ('train','val'):
        continued, generated, held = [outcomes(root / condition / split) for condition in
                ('six-game-validation','six-game-recorded-boundary','six-game-boundary-hold')]
        result[split] = {}
        for game, cases in continued.items():
            moving = generated[game]
            frozen = held[game]
            assert cases.keys()==moving.keys()==frozen.keys()
            result[split][game] = dict(continuous=sum(cases.values()), recorded=sum(moving.values()),
                frozen=sum(frozen.values()), total=len(cases),
                rescued=[k for k in cases if moving[k] and not cases[k]],
                rescued_beyond_freeze=[k for k in cases if moving[k] and not cases[k] and not frozen[k]],
                lost=[k for k in cases if cases[k] and not moving[k]])
    jsonout(result,root / 'six-game-recorded-boundary/with-frozen-control.json')
    for s, games in result.items():
        print(s,{g:(r['continuous'],r['recorded'],r['frozen'],len(r['rescued_beyond_freeze'])) for g,r in games.items()})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    parser.add_argument('--compare',action='store_true')
    args=parser.parse_args()
    (compare if args.compare else score)(args.step)
