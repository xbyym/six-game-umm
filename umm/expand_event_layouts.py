"""Render additional training-only layouts for bell response and color-swapped gates."""
import hashlib
import importlib.util
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from runtime_paths import PROJECT, RUNTIME as RAW, EXTRA as DEST, SIMULATOR
sys.path.insert(0, str(SIMULATOR))
import build as games

spec = importlib.util.spec_from_file_location('ground_truth', PROJECT / 'annotations/build.py')
ground = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ground)


def layouts():
    old = json.loads((RAW/'dataset-v2/layout-plan.json').read_text())
    used = {s['geometry_hash'] for s in old}
    held_families = {s['route_family'] for s in old if s['split'] != 'train'}
    for game in ('cloister', 'ruins'):
        count = 0
        for seed in range(6740000, 6940000):
            if game == 'cloister':
                layout = games.classic.layout(game, seed)
                if not layout:
                    continue
                geometry = [game, *[layout[k] for k in ('initial','switch','receiver','goal','mirror','commands')]]
                family = [game, *[layout[k] for k in ('commands','primary','secondary')]]
            else:
                layout = games.navigation.layout(game, seed)
                if not layout:
                    continue
                geometry = [game, *[layout[k] for k in ('floor','station','gates')]]
                family = [game, layout['choices']]
            gh, fh = [games.digest(games.jd(v)) for v in (geometry, family)]
            if gh in used or fh in held_families or int(fh[:8],16)%8 < 2:
                continue
            used.add(gh)
            yield game, count, layout, gh
            count += 1
            if count == 48:
                break
        assert count == 48


def build_group(task):
    game, index, layout, geometry = task
    group = f'{game}-extra-{index:03d}'
    dest = DEST/group
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"layout.json").write_text(json.dumps(layout))
    rows = []
    for color in ((0,1) if game == 'ruins' else (None,)):
        variant = dict(layout)
        if color is not None:
            variant['color'] = color
        frames_by_rule = []
        for mode in (0,1):
            sim = games.classic if game=='cloister' else games.navigation
            case = 'full' if game=='cloister' else 'route1'
            frames, episode = sim.episode(game,variant,case,mode)
            episode.update(game=game,mode=mode)
            station, objects = ground.xy_data(game, variant)
            name = f'{group}-c{color}-r{mode}'
            rgb = np.stack([np.asarray(f) for f in frames])
            frames_by_rule.append(rgb)
            np.savez_compressed(dest/(name+'.npz'), rgb=rgb)
            for start in range(0,len(rgb)-8,4):
                target=ground.make_target(episode,variant,start,objects,station,None)
                for a in target['actions']:
                    a.pop('state_after')
                rows.append(dict(id=f'{name}-f{start:02d}',group=group,game=game,kind='recorded',
                    input=dict(image=hashlib.sha256(rgb[start].tobytes()).hexdigest(),rule=episode['rule'],actions=episode['actions'][start//4:start//4+2]),
                    source=dict(episode=name,frame=start,geometry_hash=geometry,archive=str((dest/(name+'.npz')).relative_to(DEST))),
                    target=target))
        assert np.array_equal(frames_by_rule[0][0],frames_by_rule[1][0])
        assert np.any(frames_by_rule[0]!=frames_by_rule[1])
    return rows


if __name__ == '__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    tasks=list(layouts())
    random.Random(17).shuffle(tasks)
    tmp=DEST/'train.jsonl.partial'
    with tmp.open('w') as out, ProcessPoolExecutor(8) as pool:
        for idx,rows in enumerate(pool.map(build_group,tasks)):
            out.writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
            if idx%8==0:print(idx+1,len(tasks),flush=True)
    tmp.replace(DEST/'train.jsonl')
