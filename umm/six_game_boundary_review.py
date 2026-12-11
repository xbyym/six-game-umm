"""Intervene after two seconds: continue the same actions from the recorded boundary frame."""
import argparse
import json

import cv2
import numpy as np
import torch

import joint
from check_bell_guard import video
from simple_event_audit import write_movie
from simple_event_data import RUN, Recordings
from six_game_event_scores import score_persistence, score_split
from test_video_review import ReviewModel, render_block
from train_understanding import jsonout


def outcomes(folder):
    records = json.loads((folder / 'scores.json').read_text())
    persistence = json.loads((folder / 'persistence.json').read_text())
    result = {game: {r['id']: r['both'] for r in score['records']} for game, score in records.items()}
    for game, score in persistence.items():
        result[game] = {r['id']: r['both_times'] for r in score['cases']}
    return result


@torch.inference_mode()
def run(step):
    root = RUN / f'audit-{step:06d}'
    baseline = root / 'six-game-validation'
    dest = root / 'six-game-recorded-boundary'
    selection = json.loads((baseline / 'selection.json').read_text())
    assert (baseline / 'val/persistence.json').is_file()
    dest.mkdir(exist_ok=True)
    jsonout(selection, dest / 'selection.json')
    joint.cuda = lambda _: torch.device('cuda:0')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for i, gb in enumerate((3.4, 3.7)):
        torch.cuda.set_per_process_memory_fraction(gb * 2**30 / torch.cuda.get_device_properties(i).total_memory, i)
    data = Recordings(None)
    net = ReviewModel(RUN / 'checkpoints' / f'step-{step:06d}', data.labels)
    codec = joint.Codec(torch.device('cuda:1'))
    codec.vae.model.requires_grad_(False).eval()
    comparison = {}
    for split in ('train', 'val'):
        folder = dest / split
        folder.mkdir(exist_ok=True)
        rows = {r['id']: r for r in data.splits[split]}
        for game, keys in selection[split].items():
            for key in keys:
                path = folder / (key + '.mp4')
                if path.is_file():
                    continue
                old = video(baseline / split / path.name)
                assert old.shape == (16, 512, 512, 3)
                clips = []
                for mode in (0, 1):
                    r = rows[key.replace('-r0-', f'-r{mode}-')]
                    src = r['source']
                    following = rows[src['episode'] + f"-f{src['frame']+8:02d}"]
                    real = data.frames(following)
                    assert np.array_equal(data.frames(r)[-1], real[0])
                    anchor = cv2.resize(real[0], (320, 320), interpolation=cv2.INTER_CUBIC)
                    second = render_block(net, codec, following, real[0], anchor, 5120)
                    second = np.stack([cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA) for frame in second])
                    actual, predicted = np.split(old[:, mode*256:(mode+1)*256], 2, axis=2)
                    clips.append((np.concatenate((actual[:8], real[1:])), np.concatenate((predicted[:8], second))))
                part = path.with_suffix('.tmp.mp4')
                write_movie(part, clips)
                part.replace(path)
            print(split, game, len(keys), flush=True)

        def exact_first_half(path):
            # Re-encoding a video can change the first segment. Use the exact baseline pixels for scoring it.
            old = video(baseline / split / path.name)
            generated = video(path)
            assert old.shape == generated.shape == (16, 512, 512, 3)
            generated[:8] = old[:8]
            return generated

        score_split(dest, split, exact_first_half)
        score_persistence(dest, split, exact_first_half)
        old, new = outcomes(baseline / split), outcomes(folder)
        comparison[split] = {}
        for game, before in old.items():
            after = new[game]
            assert before.keys() == after.keys()
            comparison[split][game] = dict(
                total=len(before), continued=sum(before.values()), recorded_boundary=sum(after.values()),
                rescued=[k for k in before if not before[k] and after[k]],
                lost=[k for k in before if before[k] and not after[k]])
        jsonout(comparison, dest / 'comparison.json')
        print(split, {g:(v['continued'],v['recorded_boundary']) for g,v in comparison[split].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int)
    run(parser.parse_args().step)
