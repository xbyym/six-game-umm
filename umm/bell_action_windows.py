"""Measure a four-action rollout that starts a fresh generation block at an item-use command."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import joint
from check_bell_guard import assess
from simple_event_audit import write_movie
from simple_event_data import RUN, Recordings
from test_video_review import ReviewModel, render_block


def blocks(commands):
    """Keep the use-item command and the immediately following move in one block."""
    start = 0
    while start < len(commands):
        pair = commands[start:start + 2]
        emit = len(pair)
        if len(pair) == 2 and pair[0]['button'] != 'use_item' and pair[1]['button'] == 'use_item':
            emit = 1
        if len(pair) == 1:
            pair = pair + [dict(move='stay', button='none')]
        yield start, pair, emit
        start += emit


def noise_for_actions(count):
    # Reproduce the original two-action noise on each absolute action, even after a boundary moves.
    chunks = []
    for index in range(0, count + 1, 2):
        rng = torch.Generator(device='cuda:0').manual_seed(5119 + index // 2)
        chunks.append(torch.randn((2, 20, 20, 48), generator=rng, device='cuda:0'))
    return torch.cat(chunks)


def rollout(net, codec, row, commands, first, noise):
    anchor = cv2.resize(first, (320, 320), interpolation=cv2.INTER_CUBIC)
    observed = first
    generated = []
    for start, pair, emit in blocks(commands):
        condition = dict(row, input=dict(row['input'], actions=pair))
        clip = render_block(net, codec, condition, observed, anchor, 5119,
                            noise=noise[start:start + 2])
        generated.extend(clip[:4 * emit])
        anchor = generated[-1]
        observed = cv2.resize(anchor, (256, 256), interpolation=cv2.INTER_CUBIC)
    return np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in generated])


def fixed_rollout(net, codec, row, following, initial):
    anchor = cv2.resize(initial, (320, 320), interpolation=cv2.INTER_CUBIC)
    first = render_block(net, codec, row, initial, anchor, 5119)
    boundary = cv2.resize(first[-1], (256, 256), interpolation=cv2.INTER_CUBIC)
    second = render_block(net, codec, following, boundary, first[-1], 5120)
    return np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
                     for f in np.concatenate((first, second))])


def save_clip(path, pairs):
    partial = path.with_suffix('.partial.mp4')
    write_movie(partial, pairs)
    partial.replace(path)


@torch.inference_mode()
def review(step):
    root = RUN / f'audit-{step:06d}'
    if not (root/'summary.json').is_file():
        raise ValueError('Complete the train-first checkpoint evaluation first.')
    joint.cuda = lambda _: torch.device('cuda:0')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for i, gib in enumerate((3.4, 3.7)):
        torch.cuda.set_per_process_memory_fraction(gib * 2**30 / torch.cuda.get_device_properties(i).total_memory, i)
    data = Recordings(None)
    net = ReviewModel(RUN/'checkpoints'/f'step-{step:06d}', data.labels)
    codec = joint.Codec(torch.device('cuda:1'))
    codec.vae.model.requires_grad_(False).eval()
    dest = root/'item-use-windows'
    dest.mkdir(exist_ok=True)
    for split, baseline in [('train-replay', 'rollout-train-replay'), ('train', 'all-bell-train'), ('val', 'all-bell-val')]:
        original = root/baseline
        if not (original/'layout-scores.json').is_file():
            raise FileNotFoundError(f'Missing baseline rollout scores in {original}.')
        rows = {r['id']: r for r in data.splits['val' if split == 'val' else 'train']}
        folder = dest/('all-bell-' + split)
        folder.mkdir(exist_ok=True)
        fixed_folder = dest/'fixed'/('all-bell-' + split)
        fixed_folder.mkdir(parents=True, exist_ok=True)
        schedules = {}
        for previous in sorted(original.glob('cloister-*.mp4')):
            key = previous.stem
            fixed_clips, clips = [], []
            for mode in (0, 1):
                row = rows[key.replace('-r0-', f'-r{mode}-')]
                src = row['source']
                following = rows[src['episode'] + f"-f{src['frame'] + 8:02d}"]
                commands = row['input']['actions'] + following['input']['actions']
                schedule = [n for _, _, n in blocks(commands)]
                a, b = data.frames(row), data.frames(following)
                assert np.array_equal(a[-1], b[0])
                if mode == 0:
                    first, first_commands = a[0], commands
                    schedules[key] = schedule
                else:
                    assert np.array_equal(first, a[0]) and commands == first_commands
                truth = np.concatenate((a[1:], b[1:]))
                fixed = fixed_rollout(net, codec, row, following, a[0])
                pred = (fixed if schedule == [2, 2] else
                        rollout(net, codec, row, commands, a[0], noise_for_actions(len(commands))))
                fixed_clips.append((truth, fixed))
                clips.append((truth, pred))
            save_clip(fixed_folder / previous.name, fixed_clips)
            target = folder / previous.name
            if schedule == [2, 2]:
                target.unlink(missing_ok=True)
                target.symlink_to((fixed_folder / previous.name).resolve())
            else:
                save_clip(target, clips)
        assess(fixed_folder)
        assess(folder)
        joint.jsonout(schedules, folder/'schedules.json')
        baseline_counts = json.loads((fixed_folder/'layout-scores.json').read_text())['counts']
        counts = json.loads((folder/'layout-scores.json').read_text())['counts']
        print(split, 'changed schedules', sum(s != [2, 2] for s in schedules.values()),
              'baseline', baseline_counts, 'item-aligned', counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int)
    review(parser.parse_args().step)
