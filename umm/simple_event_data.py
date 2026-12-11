"""Real recorded blocks and fresh paired training layouts for the simplified UMM run."""
import hashlib
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from native_features import PROJECT
from train_understanding import OUTDIR, vocab

from runtime_paths import RUNTIME, EXTRA, OUTPUTS, CACHE

RAW = RUNTIME / 'dataset-v2'
RUN = OUTPUTS / 'umm_event_simple_from10000'
PARENT = OUTDIR/'joint-paired/checkpoints/step-010000'


class Recordings:
    def __init__(self, codec, *, remaining_four=None):
        self.codec=codec
        self.video={r['id']:RAW/r['video'] for line in (RAW/'episodes.jsonl').open() if (r:=json.loads(line))}
        archives = list(OUTDIR.glob('*.zip'))
        if len(archives) != 1:
            raise FileNotFoundError(f'Expected one six-game annotation ZIP in {OUTDIR}, found {len(archives)}')
        with zipfile.ZipFile(archives[0]) as archive:
            self.splits={s:[json.loads(line) for line in archive.open(s+'.jsonl')] for s in ('train','val','test')}
        original=self.splits['train']
        self.labels=vocab(original)
        self.splits={s:[r for r in rows if r['kind']=='recorded'] for s,rows in self.splits.items()}
        extra=[json.loads(line) for line in (EXTRA/'train.jsonl').open()]
        held={r['source']['geometry_hash'] for s in ('test','val') for r in self.splits[s]}
        held_imgs={r['input']['image'].split('/')[-1].removesuffix('.png') for s in ('test','val') for r in self.splits[s]}
        assert all(r['source']['geometry_hash'] not in held and r['input']['image'] not in held_imgs for r in extra)
        self.splits['train'].extend(extra)
        self.audit_train=tuple(self.splits['train'])
        if remaining_four is None:
            config=RUN/'config.json'
            remaining_four=config.is_file() and bool(json.loads(config.read_text()).get('remaining_four_from'))
        self.with_remaining_four=remaining_four
        if remaining_four:
            root=EXTRA/'remaining-four'
            receipt=json.loads((root/'ready.json').read_text())
            raw=(root/'train.jsonl').read_bytes()
            assert hashlib.sha256(raw).hexdigest()==receipt['sha256']
            additions=[json.loads(line) for line in raw.splitlines()]
            assert len(additions)==receipt['total']
            assert all(r['source']['geometry_hash'] not in held and r['input']['image'] not in held_imgs for r in additions)
            self.splits['train'].extend(additions)
        self.pool=defaultdict(list)
        for r in self.splits['train']:
            event=any(a['events'] for a in r['target']['actions'])
            self.pool[r['game'],event].append(r)
        self.games=sorted({g for g,e in self.pool})
        CACHE.mkdir(exist_ok=True)

    def frames(self,r):
        src=r['source'];i=src['frame']
        if 'archive' in src:
            with np.load(EXTRA/src['archive']) as a:
                return a['rgb'][i:i+9]
        cap=cv2.VideoCapture(str(self.video[src['episode']]))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            frames=[]
            for _ in range(9):
                ok,bgr=cap.read()
                if not ok:raise IOError(r['id'])
                frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            return np.stack(frames)
        finally:
            cap.release()

    def item(self,r):
        p=CACHE/(r['id']+'.pt')
        if not p.is_file():
            rgb=self.frames(r)
            frames=np.stack([cv2.resize(f,(320,320),interpolation=cv2.INTER_CUBIC) for f in rgb])
            z=self.codec.encode(frames).cpu().half()
            h=self.codec.encode(np.repeat(frames[:1],9,0)).cpu().half()
            tmp=p.with_suffix(f'.{os.getpid()}.tmp')
            torch.save((torch.from_numpy(rgb[0].copy()),h,z[1:]),tmp)
            tmp.replace(p)
        return tuple(t.cuda() for t in torch.load(p,map_location='cpu',weights_only=True))

    def sample(self,rng,count,fit):
        rows=[]
        for _ in range(count):
            if rng.random()<0.20:
                rows.append(rng.choice(fit))
            else:
                game=rng.choice(self.games)
                rows.append(rng.choice(self.pool[game,rng.random()<0.7]))
        return rows

    def audit_pairs(self,split,per_game,exclude=()):
        by=defaultdict(list)
        rows_for_audit=self.audit_train if split=='train' else self.splits[split]
        for r in rows_for_audit:
            x=r['input']; s=r['source']
            by[(r['game'],s['episode'].rsplit('-r',1)[0],s['frame'],x['image'])].append(r)
        groups=defaultdict(list)
        for (game,episode,frame,image),rows in sorted(by.items()):
            if len(rows)!=2:continue
            a,b=sorted(rows,key=lambda r:r['id'])
            if a['input']['actions']!=b['input']['actions'] or a['input']['rule']==b['input']['rule']:continue
            ev=[[e['name'] for ac in r['target']['actions'] for e in ac['events']] for r in (a,b)]
            if ev[0]==ev[1]:continue
            if game=='cloister' and not any('巡游者' in e for es in ev for e in es):continue
            if game=='ruins' and not any('门打开' in e for es in ev for e in es):continue
            groups[game].append((a,b))
        import random
        pairs=[]
        for game,items in sorted(groups.items()):
            random.Random(2719).shuffle(items)
            seen=set()
            for pair in items:
                group=pair[0]['group']
                if group in seen or group in exclude:continue
                a,b=[self.frames(r) for r in pair]
                if (np.abs(a[1:].astype(np.int16)-b[1:]).max(-1)>25).sum()<24:continue
                seen.add(group);pairs.append(pair)
                if len(seen)==per_game:break
        return pairs
