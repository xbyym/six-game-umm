"""Add 48 train-only layouts each for ferry, freight, garden and marsh."""
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from PIL import Image

from expand_event_layouts import DEST, RAW, games, ground


OUT = DEST / 'remaining-four'
GAME_NAMES = ('ferry', 'freight', 'garden', 'marsh')


def layouts():
    original = [json.loads(line) for line in (RAW/'dataset-v2/episodes.jsonl').open()]
    used = {r['geometry_hash'] for r in original}
    held = {r['route_family'] for r in original if r['split'] != 'train'}
    result = []
    for game in GAME_NAMES:
        directions = Counter()
        for seed in range(7520000, 7720000):
            sim = games.navigation if game == 'marsh' else games.classic
            layout = sim.layout(game, seed)
            if layout is None:
                continue
            if game == 'marsh':
                direction = layout['orientation']; quota = 6
                geometry = [game, layout['floor'], layout['station'], layout['gates']]
                family = [game, layout['choices']]
            else:
                direction = layout['mirror']; quota = 24
                geometry = [game, *[layout[k] for k in ('initial','switch','receiver','goal','mirror','commands')]]
                family = [game, *[layout[k] for k in ('commands','primary','secondary')]]
            gh, fh = [games.digest(games.jd(x)) for x in (geometry, family)]
            if directions[direction] == quota or gh in used or fh in held or int(fh[:8], 16)%8 < 2:
                continue
            used.add(gh)
            index = sum(directions.values())
            result.append(dict(game=game, group=f'{game}-extra2-{index:03d}', layout=layout,
                               geometry_hash=gh, route_family=fh))
            directions[direction] += 1
            if index == 47:
                break
        assert sum(directions.values()) == 48
    return result


def silhouette(im, value):
    colored = Image.new('RGBA', im.size, (value, value, value, 255))
    colored.putalpha(im.getchannel('A'))
    return colored


def actor_mask(sim, game, layout, case, mode):
    # Black/white renders isolate the composited player alpha even where a prop occludes the actor.
    take = sim.take
    sprite = games.classic.sprite
    masks = []
    for value in (0, 255):
        @lru_cache(None)
        def masked_take(key, index, mirror=False):
            im = take(key,index,mirror)
            return silhouette(im,value) if key == 'courier-walk' else im
        @lru_cache(None)
        def masked_sprite(key):
            im = sprite(key)
            return silhouette(im,value) if key == 'player' else im
        with patch.object(sim,'take',masked_take), patch.object(games.classic,'sprite',masked_sprite):
            frames,_ = sim.episode(game,layout,case,mode)
        masks.append(np.stack([np.asarray(f)[:,:,0] for f in frames[::4]]).astype(np.int16))
    return np.clip(masks[1]-masks[0],0,255).astype(np.uint8)


def build(spec):
    game,group,layout = spec['game'],spec['group'],spec['layout']
    folder = OUT/group; folder.mkdir(exist_ok=True)
    (folder/'layout.json').write_text(json.dumps(layout))
    nav = game == 'marsh'
    sim = games.navigation if nav else games.classic
    arms = [(f'arrow{c}', 'route1', dict(layout,color=c)) for c in (0,1)] if nav else [
        ('active','full',layout),('omitted','omit',layout)]
    all_rows = []
    observed = {}
    for arm,case,variant in arms:
        first = None
        for mode in (0,1):
            key = f'{group}-{arm}-r{mode}'
            frames,ep = sim.episode(game,variant,case,mode)
            ep.update(game=game,mode=mode)
            assert len(frames)==49 and len(ep['actions'])==12
            triggers=[p for p in ep['pulses'] if p['column']==0]
            assert len(triggers)==int(case!='omit'),key
            if nav:
                pulse=triggers[0]['frame']
                observed[arm,mode]=ep['observed_xy'][((pulse+3)//4)*4]
            rgb=np.stack([np.asarray(f) for f in frames])
            if mode==0:first=rgb[0].copy()
            else:assert np.array_equal(first,rgb[0]),key
            alpha=actor_mask(sim,game,variant,case,mode)
            assert alpha.shape==(13,256,256) and all(m.max()>24 for m in alpha)
            name=folder/(key+'.npz')
            part=name.with_suffix('.partial.npz')
            np.savez_compressed(part,rgb=rgb);part.replace(name)
            station,objects=ground.xy_data(game,variant)
            for start in range(0,41,4):
                target=ground.make_target(ep,variant,start,objects,station,alpha[start//4])
                for action in target['actions']:action.pop('state_after')
                all_rows.append(dict(id=f'{key}-f{start:02d}',group=group,game=game,kind='recorded',
                    input=dict(image=hashlib.sha256(rgb[start].tobytes()).hexdigest(),rule=ep['rule'],
                               actions=ep['actions'][start//4:start//4+2]),
                    source=dict(episode=key,frame=start,geometry_hash=spec['geometry_hash'],
                                archive=str(name.relative_to(DEST))),target=target))
    if nav:
        assert observed['arrow0',0]==observed['arrow1',1] and observed['arrow0',1]==observed['arrow1',0]
        assert observed['arrow0',0]!=observed['arrow0',1]
    assert len(all_rows)==44
    return all_rows


def main():
    OUT.mkdir(exist_ok=True)
    planned=layouts()
    assert len(planned)==192 and len({s['geometry_hash'] for s in planned})==192
    (OUT/'layouts.json').write_text(json.dumps(planned,ensure_ascii=False))
    part=OUT/'train.jsonl.partial'
    with ProcessPoolExecutor(8) as pool, part.open('w') as out:
        for n,rows in enumerate(pool.map(build,planned),1):
            out.writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
            if n%8==0:print(n,len(planned),flush=True)
    part.replace(OUT/'train.jsonl')
    print(OUT,flush=True)


if __name__=='__main__':
    main()
