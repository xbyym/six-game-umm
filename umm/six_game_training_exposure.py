"""Count how often each four-second training case was actually sampled as two separate blocks."""
import argparse
import json
import random
from collections import Counter
from statistics import median

from simple_event_data import RUN, Recordings
from train_understanding import jsonout


def measure(step, expanded=False):
    source = 'six-game-expanded-training' if expanded else 'six-game-full-training'
    root = RUN / f'audit-{step:06d}' / source
    selected = json.loads((root / 'selection.json').read_text())['train']
    config = json.loads((RUN / 'config.json').read_text())
    batches = {p['from_step']: p['per_gpu'] for p in config['batch_history']}
    data = Recordings(None, remaining_four=False)
    rows = {r['id']: r for r in data.splits['train']}
    fit = [rows[k] for k in config['fit_ids']]
    fit_and_response = fit + [rows[k] for k in config['guard_replay_ids']]
    visits = Counter()
    total = 0
    for update in range(min(batches), step + 1):
        if update == config.get('remaining_four_from'):
            data = Recordings(None, remaining_four=True)
            rows.update((r['id'],r) for r in data.splits['train'])
        if update in batches:
            batch = batches[update]
        pool = fit_and_response if update >= config['guard_replay_from'] else fit
        for rank in range(config['world_size']):
            rng = random.Random(95101 + 97 * update + rank)
            visits.update(r['id'] for r in data.sample(rng, batch, pool))
            total += batch
    assert sum(visits.values()) == total
    replayed = {r['id'] for r in fit_and_response}
    result = {}
    for game, keys in selected.items():
        cases = []
        for key in keys:
            trigger, following = [], []
            for mode in (0, 1):
                first = key.replace('-r0-', f'-r{mode}-')
                source = rows[first]['source']
                second = source['episode'] + f"-f{source['frame'] + 8:02d}"
                assert second in rows
                trigger.append(first)
                following.append(second)
            cases.append(dict(id=key, trigger=[visits[k] for k in trigger],
                              following=[visits[k] for k in following],
                              replayed=any(k in replayed for k in trigger + following)))
        result[game] = cases
        ordinary = [c for c in cases if not c['replayed']]
        print(game, len(ordinary), [(k, median(n for c in ordinary for n in c[k])) for k in ('trigger', 'following')])
    jsonout(dict(from_step=min(batches), through_step=step, total_draws=total, cases=result),
            root / 'training-exposure.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', type=int)
    parser.add_argument('--expanded', action='store_true', help='Count actual draws of the added layout pairs.')
    args = parser.parse_args()
    measure(args.step,args.expanded)
