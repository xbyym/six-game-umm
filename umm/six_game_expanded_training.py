"""Evaluate the recorded primary event on each added training layout with the original four-second scorer."""
import argparse
import json

import cv2
import numpy as np
import torch

from action_rule_review import source_layout
from expand_event_layouts import games
from simple_event_audit import write_movie
from simple_event_data import RUN, Recordings
from six_game_event_readout import load_model
from six_game_event_review import PRIMARY, movie
from six_game_event_scores import score_persistence, score_split


def save_json(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def reference_rows(data, by_id, game, index):
    group, layout = source_layout(game, 'expanded', index)
    navigation = game in ('marsh', 'ruins')
    simulator = games.navigation if navigation else games.classic
    if navigation:
        prefix = 'c' if game == 'ruins' else 'arrow'
        arm = f"{prefix}{layout['color']}"
    else:
        arm = 'cNone' if game == 'cloister' else 'active'
    episodes = {}
    initial = None
    for mode in (0, 1):
        frames, episode = simulator.episode(game, layout, 'route1' if navigation else 'full', mode)
        pulse = next(p for p in episode['pulses'] if p['column'] == 0)
        start = 8 * ((pulse['frame'] - 1) // 8)
        name = f'{group}-{arm}-r{mode}'
        phases = []
        for t in (start, start + 8):
            row = by_id[f'{name}-f{t:02d}']
            assert row['input']['rule'] == episode['rule']
            assert row['input']['actions'] == episode['actions'][t//4:t//4 + 2]
            assert np.array_equal(data.frames(row), np.stack([np.asarray(im) for im in frames[t:t + 9]]))
            phases.extend(row['input']['actions'])
        obs = np.asarray(frames[start])
        if initial is None:
            initial, commands, first = obs, phases, f'{name}-f{start:02d}'
        else:
            assert np.array_equal(initial, obs) and commands == phases
            assert first.replace('-r0-', '-r1-') == f'{name}-f{start:02d}'
        episodes[name] = {k: episode[k] for k in ('pulses', 'source_indices', 'observed_xy')}
    return first, episodes


def prepare(dest, data, rows):
    selected = {}
    episodes = {}
    for game in PRIMARY:
        selected[game] = []
        for index in range(48):
            key, pair = reference_rows(data, rows, game, index)
            selected[game].append(key)
            episodes.update(pair)
        print(game, len(selected[game]), 'recorded pairs matched', flush=True)
    assert len(episodes) == 576
    save_json(dest/'recorded-episodes.json', episodes)
    save_json(dest/'selection.json', {'train': selected})


@torch.inference_mode()
def render(step, dest):
    audit = RUN/f'audit-{step:06d}'
    dest.mkdir(exist_ok=True)
    data = Recordings(None)
    rows = {r['id']: r for r in data.splits['train']}
    if not (dest/'selection.json').is_file():
        prepare(dest, data, rows)
    selected = json.loads((dest/'selection.json').read_text())['train']
    folder = dest/'train'
    folder.mkdir(exist_ok=True)
    model, codec = load_model(step, data.labels)
    small = audit/'six-game-trigger-vs-wait/expanded'
    for i in range(48):
        for game, keys in selected.items():
            key = keys[i]
            out = folder/(key+'.mp4')
            if out.exists():
                continue
            first = rows[key]
            group, start = first['group'], first['source']['frame']
            cached = small/(group+'-trigger.mp4')
            metadata = small/(group+'.json')
            if cached.is_file() and metadata.is_file() and json.loads(metadata.read_text())['start'] == start:
                # The matched simulator and the training row have the same observation and four commands.
                out.symlink_to(cached.resolve())
                continue
            clips = []
            for mode in (0, 1):
                row = rows[key.replace('-r0-', f'-r{mode}-')]
                following = rows[row['source']['episode'] + f'-f{start+8:02d}']
                first_block, second_block = data.frames(row), data.frames(following)
                assert np.array_equal(first_block[-1],second_block[0])
                pred = movie(model, codec, row, following, first_block[0])
                clips.append((np.concatenate((first_block[1:], second_block[1:])), pred))
            tmp = out.with_suffix('.tmp.mp4')
            write_movie(tmp, clips)
            tmp.replace(out)
        print(i+1, 'expanded layouts per game', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int)
    parser.add_argument('--score-only', action='store_true', help='Score the saved training videos.')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    destination = RUN/f'audit-{args.step:06d}/six-game-expanded-training'
    if not args.score_only:
        render(args.step,destination)
    episodes = json.loads((destination/'recorded-episodes.json').read_text())
    score_split(destination,'train',episodes=episodes)
    score_persistence(destination,'train',episodes=episodes)
