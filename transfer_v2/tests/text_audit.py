"""Which opposing rules can a frozen pure generator distinguish at its input? No model predictions are used."""
from world import *
from tokenizers import Tokenizer
from collections import Counter
tok=Tokenizer.from_file(str(Path(os.environ['P'])/'models/lance/Lance_3B_Video/tokenizer.json'))
source=Path(os.environ['OS'])/'pure5k/text-vocab.json'
W,S=map(lambda k:Path(os.environ[k]),('GWORK','S'))
vocab=json.loads(source.read_text());before=set(map(int,vocab))
txt={code:tuple(tok.encode(t['rule'],add_special_tokens=False).ids)for code,t in R.items()}
added={v for k,y in txt.items()if R[k]['group']=='A' for v in y if v not in before}
assert len(before)==71 and len(added)==23 and all(set(x)<=added|before for x in txt.values())
assert len(set(txt.values()))==len(txt)
def frozen(x):return tuple(t if t in before else -1 for t in x)
results={};stats={}
for subset in ('val','testA','testB','testC'):
 data=[json.loads(r)for r in open(W/(subset+'.jsonl'))]
 for game in (D,F):
  counted=Counter();examples=[]
  for a,b in zip(data[::2],data[1::2]):
   if a['game']!=game:continue
   assert a['pair']==b['pair']and a['image']==b['image']and a['actions']==b['actions']
   av,bv=txt[a['code']],txt[b['code']]
   assert av!=bv
   noextra=set(av+bv)<=before
   same=frozen(av)==frozen(bv)
   label='frozen_equal' if same else 'known_only' if noextra else 'contains_new'
   counted[label]+=1
   result=dict(split=subset,game=game,group=a['group'],pair=a['pair'],code_a=a['code'],code_b=b['code'],knowledge=label,old_objects=a['kind']=='old_objects')
   assert a['pair'] not in results
   results[a['pair']]=result
   if same and len(examples)<2:examples.append([a['rule'],b['rule']])
  stats[subset+'/'+game]=dict(counted)
  print(subset,game,dict(counted))
  if examples:print('same encoded',examples[0])
audit=dict(vocabulary=len(before),added=len(added),statistics=stats,examples=results)
path=S/'data'/'frozen-text-audit.json'
if path.exists():assert audit==json.loads(path.read_text())
else:path.write_text(json.dumps(audit,ensure_ascii=False))
