"""Verify new training inputs, timing, labels and separation before exposing them to the trainer."""
import hashlib
import json
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from simple_event_data import EXTRA,RAW,Recordings
from train_understanding import jsonout


def validate():
    out=EXTRA/'remaining-four';manifest=out/'train.jsonl'
    data=Recordings(None,remaining_four=False)
    existing={r['id'] for split in data.splits.values() for r in split if not r['source'].get('archive','').startswith('remaining-four/')}
    original=[json.loads(line) for line in (RAW/'episodes.jsonl').open()]
    geometry={r['geometry_hash'] for r in original}
    held_routes={r['route_family'] for r in original if r['split']!='train'}
    held_images={r['input']['image'].split('/')[-1].removesuffix('.png') for s in ('val','test') for r in data.splits[s]}
    layouts={x['group']:x for x in json.loads((out/'layouts.json').read_text())}
    assert len(layouts)==192 and len({x['geometry_hash'] for x in layouts.values()})==192
    assert all(x['geometry_hash'] not in geometry and x['route_family'] not in held_routes for x in layouts.values())
    rows=[json.loads(line) for line in manifest.open()]
    ids={r['id'] for r in rows}
    assert len(ids)==len(rows)==8448 and not ids&existing
    assert set(r['group'] for r in rows)==layouts.keys()
    by_episode=defaultdict(list)
    for r in rows:
        assert r['input']['image'] not in held_images
        assert r['source']['geometry_hash']==layouts[r['group']]['geometry_hash']
        assert set(p['name'] for p in r['target']['points'])<=set(data.labels[1])
        assert all(e['name'] in data.labels[0] for a in r['target']['actions'] for e in a['events'])
        by_episode[r['source']['episode']].append(r)
    assert len(by_episode)==768
    def check(ep_rows):
        src=ep_rows[0]['source']
        with np.load(EXTRA/src['archive']) as archive:frames=archive['rgb']
        assert frames.shape==(49,256,256,3) and frames.dtype==np.uint8
        assert {r['source']['frame'] for r in ep_rows}==set(range(0,41,4))
        for r in ep_rows:
            assert hashlib.sha256(frames[r['source']['frame']].tobytes()).hexdigest()==r['input']['image']
    with ThreadPoolExecutor(6) as pool:list(pool.map(check,by_episode.values()))
    groups=Counter(x['game'] for x in layouts.values());counts=Counter(r['game'] for r in rows)
    assert set(groups.values())=={48} and set(counts.values())=={2112}
    receipt=dict(layouts=dict(groups),episodes=len(by_episode),clips=dict(counts),total=len(rows),
                 sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    jsonout(receipt,out/'ready.json')
    print(receipt,flush=True)


if __name__=='__main__':validate()
