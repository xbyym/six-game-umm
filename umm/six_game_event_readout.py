"""Compare the first block's event predictions to the four-second video for the same rule pair."""
import argparse
import json

import cv2
import numpy as np
import torch

import joint
from simple_event_data import RUN, Recordings
from test_video_review import ReviewModel


def read_json(path):
    return json.loads(path.read_text())


def load_model(step, labels):
    joint.cuda = lambda _: torch.device('cuda:0')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    for index, gib in enumerate((3.4, 3.7)):
        torch.cuda.set_per_process_memory_fraction(gib * 2**30 / torch.cuda.get_device_properties(index).total_memory, index)
    net = ReviewModel(RUN / 'checkpoints' / f'step-{step:06d}', labels)
    codec = joint.Codec(torch.device('cuda:1'))
    codec.vae.model.requires_grad_(False).eval()
    return net, codec


def predict_events(net, codec, obs, rows):
    # Exactly the initial VAE hold, noise draw and t used by render_block at the first flow step.
    anchor = cv2.resize(obs, (320, 320), interpolation=cv2.INTER_CUBIC)
    hold = codec.encode(np.repeat(anchor[None], 9, 0)).half().to('cuda:0', dtype=torch.bfloat16)
    rng = torch.Generator(device='cuda:0').manual_seed(5119)
    x = hold[1:].float() + .3 * torch.randn(hold[1:].shape, device='cuda:0', generator=rng)
    image = torch.from_numpy(np.ascontiguousarray(obs)).to('cuda:0')
    predictions = []
    for row in rows:
        _, evidence = joint.call(net, row, image, hold, x, x.new_tensor(1.))
        predictions.append(evidence[0].sigmoid() >= .45)
    return predictions


def event_names(tensor, labels):
    return [[labels[i] for i in slot.nonzero().flatten().tolist()] for slot in tensor[0]]


@torch.inference_mode()
def compare(step, heldout, *, run=RUN, load=load_model, predict=predict_events):
    root = run / f'audit-{step:06d}'
    folder = root / ('six-game-events' if heldout == 'test' else 'six-game-validation')
    selection = read_json(folder / 'selection.json')
    splits = ('train', heldout)
    for split in splits:
        assert (folder / split / 'persistence.json').is_file()
    data = Recordings(None)
    net, codec = load(step, data.labels)
    results = {}
    for split in splits:
        rows = {r['id']: r for r in data.splits[split]}
        scores = read_json(folder / split / 'scores.json')
        persistence = read_json(folder / split / 'persistence.json')
        results[split] = {}
        for game, keys in selection[split].items():
            video = {r['id']: r['both'] for r in scores[game]['records']}
            if game in persistence:
                video = {r['id']: r['both_times'] for r in persistence[game]['cases']}
            assert set(keys) == video.keys()
            cases = []
            for key in keys:
                pair = [rows[key.replace('-r0-', f'-r{i}-')] for i in (0, 1)]
                observations = [data.frames(row)[0] for row in pair]
                assert np.array_equal(*observations) and pair[0]['input']['actions'] == pair[1]['input']['actions']
                arms = []
                targets = []
                predictions = predict(net, codec, observations[0], pair)
                for row, pred in zip(pair, predictions):
                    truth = joint.truth(row, data.labels)[2].bool()
                    assert pred.shape == truth.shape == (1, 2, len(data.labels[0]))
                    targets.append(truth)
                    arms.append(dict(id=row['id'], expected=event_names(truth, data.labels[0]),
                                     predicted=event_names(pred, data.labels[0])))
                contrast = targets[0] != targets[1]
                assert contrast.any(), key
                exact = all(torch.equal(p, t) for p, t in zip(predictions, targets))
                direction = all(torch.equal(p[contrast], t[contrast]) for p, t in zip(predictions, targets))
                cases.append(dict(id=key, exact_events=exact, rule_events=direction, video=video[key], arms=arms))
            tally = dict(layouts=len(cases), exact_events=sum(c['exact_events'] for c in cases),
                         rule_events=sum(c['rule_events'] for c in cases), video=sum(c['video'] for c in cases),
                         exact_events_with_failed_video=sum(c['exact_events'] and not c['video'] for c in cases))
            results[split][game] = dict(**tally, cases=cases)
            print(split, game, tally, flush=True)
    dest = folder / 'event-readout-vs-video.json'
    part = dest.with_suffix('.partial')
    part.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    part.replace(dest)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', type=int)
    ap.add_argument('--heldout', choices=('test', 'val'), default='test')
    args = ap.parse_args()
    compare(args.step, args.heldout)
