"""Compare closed-loop continuation from a single frame and from the last generated action."""
import argparse
import json

import cv2
import numpy as np
import torch

import joint
from bell_action_windows import noise_for_actions, save_clip
from check_bell_guard import assess
from simple_event_data import RUN, Recordings
from test_video_review import ReviewModel, render_block


def previous_action_rollout(net, codec, row, commands, initial, first_movie, noise, retain):
    frames = [initial, *first_movie]
    for current in range(2, len(commands)):
        # Start one action earlier. The anchor and all four subsequent history frames
        # were generated before this request for the next action.
        history = np.stack(frames[-5:])
        anchor = history[0]
        observed = cv2.resize(anchor, (256, 256), interpolation=cv2.INTER_CUBIC)
        condition = dict(row, input=dict(row['input'], actions=commands[current-1:current+1]))
        next_movie = render_block(net, codec, condition, observed, anchor, 5119,
                                  noise=noise[current-1:current+1],
                                  history_frames=history if retain else None)
        frames.extend(next_movie[4:])
    return np.stack(frames[1:])


@torch.inference_mode()
def review(step):
    root = RUN/f'audit-{step:06d}'
    if not (root/'summary.json').is_file():
        raise ValueError('Finish the original train-first checkpoint audit before this comparison.')
    joint.cuda = lambda _: torch.device('cuda:0')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for i, gib in enumerate((3.4, 3.7)):
        torch.cuda.set_per_process_memory_fraction(gib * 2**30 / torch.cuda.get_device_properties(i).total_memory, i)
    data = Recordings(None)
    net = ReviewModel(RUN/'checkpoints'/f'step-{step:06d}', data.labels)
    codec = joint.Codec(torch.device('cuda:1'))
    codec.vae.model.requires_grad_(False).eval()
    dest = root/'generated-action-history'
    methods = ('fixed', 'overlap', 'overlap-with-history')
    for split, previous in [('train-replay','rollout-train-replay'), ('train','all-bell-train'), ('val','all-bell-val')]:
        previous = root/previous
        if not (previous/'layout-scores.json').is_file():
            raise FileNotFoundError(previous)
        folders = {m:dest/m/('all-bell-'+split) for m in methods}
        for folder in folders.values():
            folder.mkdir(parents=True, exist_ok=True)
        rows = {r['id']:r for r in data.splits['val' if split=='val' else 'train']}
        for file in sorted(previous.glob('cloister-*.mp4')):
            if all((f/file.name).is_file() for f in folders.values()):
                continue
            clips = {m:[] for m in methods}
            for mode in (0,1):
                row = rows[file.stem.replace('-r0-',f'-r{mode}-')]
                src = row['source']
                following = rows[src['episode']+f"-f{src['frame']+8:02d}"]
                a, b = data.frames(row), data.frames(following)
                assert np.array_equal(a[-1], b[0])
                commands = row['input']['actions'] + following['input']['actions']
                if mode == 0:
                    first, original_commands = a[0], commands
                else:
                    assert np.array_equal(first,a[0]) and original_commands == commands
                initial = cv2.resize(a[0],(320,320),interpolation=cv2.INTER_CUBIC)
                first_movie = render_block(net,codec,row,a[0],initial,5119)
                boundary = cv2.resize(first_movie[-1],(256,256),interpolation=cv2.INTER_CUBIC)
                next_movie = render_block(net,codec,following,boundary,first_movie[-1],5120)
                movies = dict(fixed=np.concatenate((first_movie,next_movie)))
                noise = noise_for_actions(len(commands))
                for method,retain in [('overlap',False),('overlap-with-history',True)]:
                    movies[method] = previous_action_rollout(net,codec,row,commands,initial,first_movie,noise,retain)
                for method, movie in movies.items():
                    assert movie.shape==(16,320,320,3) and np.array_equal(movie[:8],first_movie)
                    small = np.stack([cv2.resize(f,(256,256),interpolation=cv2.INTER_AREA) for f in movie])
                    clips[method].append((np.concatenate((a[1:],b[1:])),small))
            for method,folder in folders.items():
                save_clip(folder/file.name, clips[method])
        stats = {}
        for method, folder in folders.items():
            assess(folder)
            stats[method] = json.loads((folder/'layout-scores.json').read_text())['counts']
        joint.jsonout(stats,dest/(split+'.json'))
        print(split,stats,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',type=int)
    review(ap.parse_args().step)
