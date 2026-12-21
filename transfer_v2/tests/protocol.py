import os,json,sys
from collections import Counter
from pathlib import Path
from world import *
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(Path(os.environ['P'])/'models/lance/Lance_3B_Video/tokenizer.json'))
pieces=lambda s:tok.encode(s,add_special_tokens=False).ids
sets={k:{t for a in R.values() if a['group']==k for t in pieces(a['rule'])}for k in 'ABC'}
old=set(map(int,json.load(open(Path(os.environ['OS'])/'pure5k/text-vocab.json'))))
print('old',len(old),'A new',len(sets['A']-old),'B OOV',sets['B']-sets['A']-old,'C OOV',sets['C']-sets['A']-old,'maxlen',max(len(pieces(r))for g,r in rules))
for k in 'BC':assert not sets[k]-sets['A']-old
assert max(len(pieces(r))for g,r in rules)<=64
from latents import *
rows=training();i=T/'features'
visual,pr,ix,ev=[np.load(i/(k+'.npy')) for k in ['vix','pix','index','jobs']]
for a,(v,j)in enumerate(ix):
 r=rows[a];u=rows[visual[v]];s=rows[pr[j]]
 assert (r['rule'],r['image'],r['game'])==(u['rule'],u['image'],u['game'])==(s['rule'],s['image'],s['game'])
 assert s['actions']==r['actions'] and ev[j].tolist()==[int(v),A.index(r['actions'][0]),6+A.index(r['actions'][0])*6+A.index(r['actions'][1])]
 assert r.get('legacy')or R[next(v for v,t in R.items() if t['game']==r['game'] and t['rule']==r['rule'])]['group']=='A'
print('frozen feature index and training-only rules PASS')
