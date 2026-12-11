"""Review the bell response in training and validate fixed two-block game rollouts."""
import argparse
import json

import cv2
import numpy as np
import torch

from check_bell_guard import assess
import joint
from simple_event_audit import write_movie
from simple_event_data import PARENT, RUN, Recordings
from test_video_review import ReviewModel, render_block, scores


CASES = [
    ('train-fit', 'cloister-train-040-full-r0-f08'),
    ('train-usual', 'cloister-train-008-short-r0-f16'),
    ('val', 'cloister-val-004-full-r0-f16'),
]


@torch.inference_mode()
def review(step, include_test, compare_boundary=False, all_bell=False, replay=False):
    joint.cuda = lambda _: torch.device('cuda:0')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for device, gib in enumerate([3.4, 3.7]):
        size = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(gib * 1024**3 / size, device)
    root = RUN / f'audit-{step:06d}'
    if not (root / 'summary.json').exists():
        raise ValueError('Complete the train-first block audit before rendering the rollout.')
    path = PARENT if step == 10000 else RUN / 'checkpoints' / f'step-{step:06d}'
    data = Recordings(None)
    net = ReviewModel(path, data.labels)
    codec = joint.Codec(torch.device('cuda:1'))
    codec.vae.model.requires_grad_(False).eval()
    cases = list(CASES)
    if replay:
        fit=json.loads((RUN/'config.json').read_text())['fit_ids']
        cases=[('train-replay',key) for key in fit if key.startswith('cloister-') and '-r0-' in key]
        assert len(cases)==3
    elif all_bell:
        cases=[]
        for split in (['train','val','test'] if include_test else ['train','val']):
            full=[r for r in data.splits[split] if r['game']=='cloister' and '-full-r0-' in r['id']]
            released=[r for r in full if any(e['name']=='放出铃铛' for a in r['target']['actions'] for e in a['events'])]
            assert len(released)==len({r['group'] for r in full})==len({r['group'] for r in released})
            cases.extend((split,r['id']) for r in sorted(released,key=lambda r:r['id']))
    elif include_test:
        manifest = joint.PROJECT / 'outputs/media/六游戏UMM联训_10000步_正式测试4秒/抽样清单.json'
        fixed = json.loads(manifest.read_text())
        assert set(fixed) == set(data.games)
        cases.extend(('test', pair[0][0]) for pair in fixed.values())
    for index,(split,key) in enumerate(cases):
        folder = root / (('all-bell-' if all_bell else 'rollout-') + split)
        folder.mkdir(exist_ok=True)
        last_in_split=index+1==len(cases) or cases[index+1][0]!=split
        if all_bell and (folder/(key+'.json')).is_file() and (folder/(key+'.mp4')).is_file():
            if last_in_split:
                assess(folder)
            continue
        by_id = {r['id']: r for r in data.splits['train' if split.startswith('train') else split]}
        clips = []
        reset_clips = []
        commands = []
        for mode in (0, 1):
            row = by_id[key.replace('-r0-', f'-r{mode}-')]
            next_frame = row['source']['frame'] + 8
            following = by_id[row['source']['episode'] + f'-f{next_frame:02d}']
            if split == 'test' and not all_bell:
                assert [row['id'], following['id']] == fixed[row['game']][mode]
            commands.append(row['input']['actions'] + following['input']['actions'])
            a, b = data.frames(row), data.frames(following)
            assert np.array_equal(a[-1], b[0])
            if mode == 0:
                initial = a[0]
            assert np.array_equal(a[0], initial)
            first = render_block(net, codec, row, a[0], cv2.resize(
                a[0], (320, 320), interpolation=cv2.INTER_CUBIC), 5119)
            # The next observation is the generated last frame, with no GT reset.
            last = cv2.resize(first[-1], (256, 256), interpolation=cv2.INTER_CUBIC)
            second = render_block(net, codec, following, last, first[-1], 5120)
            if compare_boundary and row['game'] == 'cloister':
                # Keep the checkpoint, commands and noise fixed; only the boundary observation changes.
                real_start = cv2.resize(b[0], (320, 320), interpolation=cv2.INTER_CUBIC)
                reset = render_block(net, codec, following, b[0], real_start, 5120)
                reset_small = np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in reset])
                reset_clips.append((b[1:], reset_small))
            pred = np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
                             for f in np.concatenate((first, second))])
            clips.append((np.concatenate((a[1:], b[1:])), pred))
        assert commands[0] == commands[1]
        write_movie(folder / (key + '.mp4'), clips)
        gt, pred = zip(*clips)
        joint.jsonout(dict(block1=scores(gt,pred,slice(0,8)),
                           block2=scores(gt,pred,slice(8,16)),
                           rollout=scores(gt,pred,slice(None))), folder / (key + '.json'))
        if row['game'] == 'cloister' and (not (all_bell or replay) or last_in_split):
            assess(folder)
            if reset_clips:
                reset_folder = root / ('true-boundary-' + split)
                reset_folder.mkdir(exist_ok=True)
                second_id = following['id'].replace('-r1-', '-r0-')
                write_movie(reset_folder / (second_id + '.mp4'), reset_clips)
                assess(reset_folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--compare-boundary', action='store_true')
    parser.add_argument('--all-bell', action='store_true', help='Review the throw on every original full-duration layout.')
    parser.add_argument('--replay',action='store_true',help='Roll out both blocks of the fixed bell training pairs.')
    args = parser.parse_args()
    if args.replay and (args.test or args.all_bell or args.compare_boundary):
        parser.error('Replay evaluates the fixed training rollouts alone.')
    if args.all_bell and args.compare_boundary:
        parser.error('The boundary intervention uses the three fixed review cases.')
    review(args.step, args.test, args.compare_boundary, args.all_bell, args.replay)
