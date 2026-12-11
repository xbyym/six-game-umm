"""Measure the crate location and the visible water branch with simulator controls."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from check_bell_guard import classic
from simple_event_data import EXTRA, RAW
from six_game_player_movement import distance, nearby_match
from six_game_event_scores import read_event_clip
from train_understanding import jsonout


def object_refs(game, layout, mode, end):
    references = []
    transparent = Image.new('RGBA', (1, 1))

    class ObjectControl(classic.Painter):
        def frame(self, state, previous):
            actual = super().frame(state, previous)
            if self.selected_index == end:
                if game == 'freight':
                    old = self.sprites['crate']
                    try:
                        self.sprites['crate'] = transparent
                        absent = super().frame(state, previous)
                    finally:
                        self.sprites['crate'] = old
                else:
                    absent = super().frame(dict(state, active=False), previous)
                ground = np.asarray(classic.to_square(actual))
                background = np.asarray(classic.to_square(absent))
                mask = distance(ground, background).max(-1) > 25
                tip_x = round(256 * state['q'][0])
                if game == 'garden':
                    # Use the outer half of the flowing branch. Exclude the valve handle and the shared stem.
                    center, _ = classic.world.xy((4, 2), layout)
                    center *= 256
                    _, qy = state['q']
                    tip_y = round(55 + 146*qy)
                    y, x = np.indices(mask.shape)
                    sign = np.sign(tip_x-center)
                    mask &= (abs(y-tip_y) < 6) & (sign*(x-center) > abs(tip_x-center)*.5)
                lamp_mask = None
                if game == 'freight':
                    toggled = np.asarray(classic.to_square(super().frame(dict(state, powered=not state['powered']), previous)))
                    gx, gy = classic.world.xy(layout['goal'], layout)
                    x, y = round(256*gx), round(55+146*gy-20*146/classic.H)
                    yy, xx = np.indices(mask.shape)
                    lamp_mask = (distance(ground, toggled).max(-1) > 25) & (abs(xx-x) <= 6) & (abs(yy-y) <= 6)
                    lamp = (toggled, lamp_mask, bool(state['powered']))
                else:
                    lamp = None
                references.append((ground, background, mask, lamp))
            self.selected_index += 1
            return actual

    ObjectControl.selected_index = 0
    with patch.object(classic, 'Painter', ObjectControl):
        classic.episode(game, layout, 'full', mode)
    assert len(references) == 1
    return references[0]


def measure_end(key, game, clip, *, frame=16):
    assert 1 <= frame <= len(clip)
    group, arm, _, offset = key.rsplit('-', 3)
    if arm == 'active':
        layout = json.loads((EXTRA/'remaining-four'/group/'layout.json').read_text())
    else:
        assert arm == 'full'
        layout = json.loads((RAW/'groups'/group/'spec.json').read_text())['layout']
    refs = [object_refs(game, layout, j, int(offset[1:])+frame) for j in (0, 1)]
    recorded, generated = [], []
    for j in (0, 1):
        a, b = np.split(clip[frame-1, j*256:(j+1)*256], 2, axis=1)
        recorded.append(a)
        generated.append(b)

    def sites(image):
        return [nearby_match(image, gold, absent, mask, radius=8 if game=='freight' else 4)
                if mask.sum() >= 12 else None for gold, absent, mask, _ in refs]

    positives = [sites(im) for im in recorded]
    negatives = [sites(ref[1]) for ref in refs]
    expected = [[True, False], [False, True]]
    calibrated = positives == expected and not any(v for pair in negatives for v in pair)
    predicted = [sites(im) for im in generated]
    result = dict(id=key, calibrated=calibrated, both=predicted==expected if calibrated else None,
                  recorded=positives, removed=negatives, generated=predicted)
    if game == 'freight':
        lamps = []
        for j, (gold, _, _, lamp) in enumerate(refs):
            toggled, mask, on = lamp
            if mask.sum() < 8:
                lamps.append(dict(visible=False, on=on))
                continue
            def margin(im):
                return float(distance(im[mask], toggled[mask]).mean() - distance(im[mask], gold[mask]).mean())
            real = margin(recorded[j])
            other = margin(recorded[1-j])
            lamps.append(dict(visible=real>2 and other < -2, on=on, generated_margin=margin(generated[j])))
        result['lamp'] = lamps
    return result


def evaluate(root, splits):
    cv2.setNumThreads(1)
    report = {}
    for split in splits:
        d = root/split
        records = json.loads((d/'scores.json').read_text())
        report[split] = {}
        for game in ('freight', 'garden'):
            cases = []
            for r in records[game]['records']:
                case = measure_end(r['id'], game, read_event_clip(root, split, r['id']))
                case['strict'] = r['both']
                cases.append(case)
            eligible = [c for c in cases if c['calibrated']]
            report[split][game] = dict(total=len(cases), eligible=len(eligible), both=sum(c['both'] for c in eligible),
                                        strict_on_eligible=sum(c['strict'] for c in eligible), cases=cases)
            print(split, game, len(eligible), sum(c['both'] for c in eligible), flush=True)
    jsonout(report, root/'crate-and-water-positions.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('splits', nargs='+', choices=('train','val','test'))
    args = ap.parse_args()
    evaluate(args.root, args.splits)
