"""Check both door states on both rules for every original route-1 layout."""
import argparse
import json

import cv2
import numpy as np
import torch

import joint
from simple_event_audit import local_scores, write_movie
from simple_event_data import PARENT, RUN, Recordings
from test_video_review import ReviewModel, render_block


def layout_pairs(data, split):
    rows = {r['id']: r for r in data.splits[split] if r['game'] == 'ruins' and '-route1-' in r['id']}
    seen = set()
    for key, row in sorted(rows.items()):
        if '-r0-' not in key:
            continue
        if not any(e['name'] == '踩中纹章' for a in row['target']['actions'] for e in a['events']):
            continue
        other = rows[key.replace('-r0-', '-r1-')]
        assert row['group'] not in seen
        assert row['input']['actions'] == other['input']['actions']
        assert row['input']['rule'] != other['input']['rule']
        assert row['target']['rune_color'] == other['target']['rune_color']
        seen.add(row['group'])
        yield row, other
    assert seen == {r['group'] for r in rows.values()}


def score_layouts(net, codec, data, split, root):
    folder = root / ('all-ruins-' + split)
    folder.mkdir(exist_ok=True)
    records = []
    for pair in layout_pairs(data, split):
        frames = [data.frames(row) for row in pair]
        assert np.array_equal(frames[0][0], frames[1][0])
        first = frames[0][0]
        first320 = cv2.resize(first, (320, 320), interpolation=cv2.INTER_CUBIC)
        clips, rules = [], []
        for i, row in enumerate(pair):
            generated = render_block(net, codec, row, first, first320, 5119)
            pred = np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in generated])
            gt, opposite = frames[i][1:], frames[1-i][1:]
            objects = local_scores(row, pred, gt, opposite, first)
            assert set(objects) == {'金门', '紫门'}
            rules.append(dict(id=row['id'], objects=objects))
            clips.append((gt, pred))
        if pair[0]['group'] in {'ruins-train-008', 'ruins-val-004', 'ruins-test-004'}:
            write_movie(folder / (pair[0]['id'] + '.mp4'), clips)
        doors = [door for r in rules for door in r['objects'].values()]
        records.append(dict(group=pair[0]['group'], color=pair[0]['target']['rune_color'], rules=rules,
                            strict=all(d['ok'] for d in doors),
                            state=all(d['own']+2 < d['alternative'] for d in doors)))
    result = dict(total=len(records), strict=sum(r['strict'] for r in records),
                  state=sum(r['state'] for r in records), records=records)
    joint.jsonout(result, folder / 'scores.json')
    print(split, 'strict', result['strict'], 'state', result['state'], 'total', result['total'], flush=True)


@torch.inference_mode()
def review(step, test):
    joint.cuda = lambda _: torch.device('cuda:0')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    # Stream layer weights when a larger training batch already owns most of this device.
    # At a mid-run handoff the GPUs may briefly appear empty before the ranks reload.
    production_batch = json.loads((RUN / 'config.json').read_text())['batch_per_gpu']
    allow_resident = step == 15000 or production_batch <= 16
    resident = allow_resident and torch.cuda.mem_get_info(0)[0] / 1024**3 >= 17
    for i, gib in enumerate([13.5 if resident else 3.4, 3.7]):
        size = torch.cuda.get_device_properties(i).total_memory
        torch.cuda.set_per_process_memory_fraction(gib * 1024**3 / size, i)
    root = RUN / f'audit-{step:06d}'
    if not (root / 'summary.json').is_file():
        raise ValueError('Complete the checkpoint training-fit audit first.')
    data = Recordings(None)
    load = PARENT if step == 10000 else RUN / 'checkpoints' / f'step-{step:06d}'
    net = ReviewModel(load, data.labels, resident_layers=36 if resident else 0)
    codec = joint.Codec(torch.device('cuda:1'))
    codec.vae.model.requires_grad_(False).eval()
    for split in (['train', 'val', 'test'] if test else ['train', 'val']):
        score_layouts(net, codec, data, split, root)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', type=int)
    ap.add_argument('--test', action='store_true')
    args = ap.parse_args()
    review(args.step, args.test)
