"""Check bell placement and marsh landing independently of exact walk-pose reconstruction."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from check_bell_guard import reference, video
from simple_event_data import EXTRA, RAW, RUN
from six_game_player_movement import distance, nearby_match, render
from six_game_event_scores import read_event_clip
from train_understanding import jsonout


def occupancy(frame, backgrounds, center):
    x, y = np.rint(np.asarray(center) * 256).astype(int)
    patch = frame[y-24:y+4, x-11:x+12].astype(np.int16)
    differences = []
    for background in backgrounds:
        for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            local = background[y-24+dy:y+4+dy, x-11+dx:x+12+dx].astype(np.int16)
            differences.append(np.abs(patch - local).max(-1))
    return int((np.min(differences, axis=0) > 42).sum())


def marsh_references(key):
    group, arm, _, offset = key.rsplit('-', 3)
    if arm.startswith('arrow'):
        layout = json.loads((EXTRA/'remaining-four'/group/'layout.json').read_text())
        layout['color'] = int(arm.removeprefix('arrow'))
    else:
        assert arm == 'route1'
        layout = json.loads((RAW/'groups'/group/'spec.json').read_text())['layout']
    return int(offset[1:]), [render('marsh', layout, j) for j in (0, 1)]


def count_landings(key, clip):
    start, references = marsh_references(key)
    trigger = next(p['frame'] for p in references[0][2]['pulses'] if p['column'] == 0)
    result = {}
    for name, t in [('landing', 4*((trigger+3)//4)), ('end', start+16)]:
        index = t-start-1
        assert 0 <= index < 16
        backgrounds = [r[1][t] for r in references]
        centers = [r[2]['observed_xy'][t] for r in references]
        assert np.linalg.norm(np.subtract(*centers)*256) > 30
        result[name] = {}
        for arm, column in [('recorded', 0), ('generated', 1)]:
            result[name][arm] = [
                [occupancy(clip[index, 256*j:256*(j+1), 256*column:256*(column+1)], backgrounds, site)
                 for site in centers] for j in (0, 1)]
    return result


def calibrate():
    # Choose the threshold from clean and VAE-reconstructed *training* videos.
    root = RUN/'codec-reference/six-game-events'
    selected = json.loads((root/'selection.json').read_text())['train']['marsh']
    present, absent = [], []
    for key in selected:
        counts = count_landings(key, video(root/'train'/(key+'.mp4')))
        for observation in counts.values():
            for source in observation.values():
                for j, sites in enumerate(source):
                    present.append(sites[j])
                    absent.append(sites[1-j])
    assert max(absent) < min(present)
    return dict(max_absent=max(absent), min_present=min(present), threshold=(max(absent)+min(present))/2)


def score_marsh(key, movie, threshold):
    counts = count_landings(key, movie)

    def correct(matrix):
        return all((v > threshold) == (j == k) for j, row in enumerate(matrix) for k, v in enumerate(row))

    calibrated = all(correct(phase['recorded']) for phase in counts.values())
    passed = all(correct(phase['generated']) for phase in counts.values())
    return dict(id=key, calibrated=calibrated, both=passed if calibrated else None, counts=counts)


def score_bell(row, movie):
    key = row['id']
    group, _, _, offset = key.rsplit('-', 3)
    start = int(offset[1:])
    details = row['detail'][0]
    i = details['bell']['frame'] - 1
    guard = details['npc']['both'] and all(d['correct'] for d in details['destinations'])
    arms = []
    for j in (0, 1):
        gold, control = reference(group, 'full', j, start, 16)
        absent, hand, _ = control['bell'][i]
        image = gold[i]
        mask = distance(image, absent).max(-1) > 25
        y, x = np.nonzero(mask)
        assert len(x) >= 12
        shifted = absent.copy()
        dx = 18 if x.max()+18 < 256 else -18
        shifted[y, x+dx] = image[y, x]

        def near(frame):
            return nearby_match(frame, image, absent, mask, radius=8)

        recorded, predicted = np.split(movie[i, j*256:(j+1)*256], 2, axis=1)
        controls = [near(q) for q in (recorded, absent, hand, shifted)]
        arms.append(dict(calibrated=controls == [True, False, False, False], controls=controls, bell=near(predicted)))
    calibrated = all(a['calibrated'] for a in arms)
    passed = guard and all(a['bell'] for a in arms)
    return dict(id=key, calibrated=calibrated, both=passed if calibrated else None, guard=guard, arms=arms)


def evaluate(root, splits):
    cv2.setNumThreads(1)
    calibration = calibrate()
    report = {}
    for split in splits:
        d = root/split
        strict = json.loads((d/'scores.json').read_text())
        persistence = json.loads((d/'persistence.json').read_text())['marsh']
        flags = {c['id']:c['both_times'] for c in persistence['cases']}
        report[split] = {}
        for game in ('marsh', 'cloister'):
            cases = []
            for row in strict[game]['records']:
                key = row['id']
                clip = read_event_clip(root, split, key)
                if game == 'marsh':
                    result = score_marsh(key, clip, calibration['threshold'])
                    result['strict'] = flags[key]
                else:
                    result = score_bell(row, clip)
                    result['strict'] = row['both']
                cases.append(result)
            valid = [c for c in cases if c['calibrated']]
            report[split][game] = dict(total=len(cases), eligible=len(valid), both=sum(c['both'] for c in valid),
                                        strict_on_eligible=sum(c['strict'] for c in valid), cases=cases)
            print(root.name, split, game, report[split][game]['both'], len(valid), len(cases), flush=True)
    jsonout(dict(marsh_training_calibration=calibration, splits=report), root/'bell-and-landing-positions.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('splits', nargs='+', choices=('train', 'val', 'test'))
    args = parser.parse_args()
    evaluate(args.root, args.splits)
