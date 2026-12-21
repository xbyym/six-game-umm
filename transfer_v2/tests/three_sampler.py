"""Reconstruct every three-dimensional generator update from the exact bank and manifest order."""
import os,hashlib,json,numpy as np
from pathlib import Path
from collections import Counter
from minibatch import TOTAL,LOCAL,WORLD,select
from latents import S,W,training
from videoio import choose
assert os.environ.get('WORLD3D')=='1'and TOTAL==192 and LOCAL==32 and WORLD==6
rows=training()
manifest=[r for r in map(json.loads,(W/'manifest.jsonl').open()) if r['split']=='train']
assert len(rows)==40000 and len(manifest)==20000
assert all(not r['legacy'] and r['block']==i%2 and r['clip']==manifest[i//2]['uid']for i,r in enumerate(rows))
assert all(r['group']=='A' for r in manifest)
for tiny in [True,False]:
    steps=500 if tiny else 5000
    tag='tiny'if tiny else 'full'
    fresh=np.arange(20000,dtype=np.int64)
    if tiny:
        fresh=np.array([i for g in ('dock','ferry_npc')for i in [j for j in fresh if rows[j*2]['game']==g][:50]])
        assert [manifest[i]['uid']for i in fresh]==[r['uid']for r in choose(manifest,'tiny')]
    assert len(fresh)==(100 if tiny else 20000)
    old=np.empty(0,dtype=np.int64)
    count=np.zeros(len(manifest),'i4')
    digest=hashlib.sha256()
    for step in range(1,steps+1):
        ix=np.concatenate([select(step,fresh,old,rank,tiny=tiny)for rank in range(WORLD)]).astype('<i4')
        assert len(ix)==len(set(ix))==TOTAL and np.all(ix[::2]%2==0) and np.array_equal(ix[::2]+1,ix[1::2])
        digest.update(ix.tobytes())
        count[ix[::2]//2]+=1
    assert (count>0).sum()==len(fresh) and count[fresh].sum()==96*steps
    if not tiny:assert np.all(count==24)
    scenes=Counter(manifest[i]['game'] for i in fresh)
    pairs=Counter(manifest[i]['pair']for i in fresh if manifest[i]['pair'])
    assert list(set(pairs.values()))==[2]
    result=dict(seed_source='generation/minibatch.py',steps=steps,global_blocks=TOTAL,global_clips=TOTAL//2,rank_blocks=LOCAL,
        unique_clips=len(fresh),games=dict(scenes),pairs=len(pairs),appearances=int(count.sum()),
        min=int(count[fresh].min()),max=int(count[fresh].max()),sha256=digest.hexdigest(),
        manifest=hashlib.sha256((W/'manifest.jsonl').read_bytes()).hexdigest(),
        input_order=hashlib.sha256(('\n'.join(manifest[i]['uid']for i in fresh)).encode()).hexdigest())
    path=S/'data'/('sampler-'+tag+'.json')
    if path.is_file():assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=1))
    print(tag,result)
