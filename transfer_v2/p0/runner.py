"""Run the unmodified generation.fit optimizer, loss and closed-loop sampler with the P0 interface."""
from commonp import *
import torch
import fit as f
import rollout as roll
from discrete import Explicit
from harddata import Bank
from predict import Fixed,infer
tag=os.environ['P0_TAG']
mode=use[tag]
is_eval=sys.argv[-1]=='eval'
if is_eval and mode=='oracle':raise ValueError('Training and validation only')
assert f.event_only and f.native and f.which=='umm'and f.TASK=='us'and f.root==jobs/uid(tag)
assert not(T/'features').exists()
assert is_eval or(tag in trained and not extra)
cfg0=f.cfg_for
restore0=f.restore
begin0=roll.rollout_batch
stamp0=roll.savejson

def restore(p):
 if mode=='implicit':return restore0(p)
 with torch.device('cuda'):net=Explicit()
 net=net.bfloat16()
 saved=f.load(p)
 miss=net.load_state_dict(saved['model'],strict=is_eval)
 assert not miss.unexpected_keys and miss.missing_keys==([]if is_eval else['head.labels.cells'])
 if is_eval:
  assert saved['step']==5000 and saved['config']['p0_training']==from_net[tag]
 else:
  assert saved['step']==read(original()/'config.json')['parent_step']
  assert p==T/'weights/initial.pt'
  assert len(saved['model'])+1==len(net.state_dict())
 assert not any(hasattr(net.head,k)for k in ('person','event','path'))
 assert not any(hasattr(l,'bridge')for l in net.layers)
 assert all(p.dtype==torch.bfloat16 for p in net.parameters())
 net.audit()
 f.info('P0 verified',tag,mode,'params',sum(p.numel()for p in net.parameters()),'table',net.head.labels.cells.numel(),'origin',p,saved['step'])
 return net

def config(net,opt,bank,micro,accum,total,start):
 conf=cfg0(net,opt,bank,micro,accum,total,start)
 base_cfg=read(original()/'config.json')
 for key in ['index_sha256','global_batch','micro','accum','tokens','warmup','seed','patch','resolution','optimizer','source','steps','weight_decay','lr','parent_step','local','fused_rotation','fused_sw']:
  assert conf[key]==base_cfg[key],(key,conf[key],base_cfg[key])
 assert conf['parameters']==base_cfg['parameters']+net.head.labels.cells.numel()
 conf.update(init=str(parent()),p0_training=tag,external_event_input=True,external_state_input=False,
  source_name='UMM top-1 IDs'if tag=='pred'else'privileged engine event IDs',view='explicit',
  base_readonly='frozen Wan VAE'+(' and frozen UMM classification'if tag=='pred'else''),
  understanding_branch='us'if tag=='pred'else None,understanding_step=500 if tag=='pred'else None,
  auxiliary_state_loss_in_understanding=True if tag=='pred'else None,explicit_label_table=json.loads(compact(plan_def())),frozen_event_positions=0,
  native_kv=False,discrete_kv_positions=2,label_sha256=digest(data/(tag+'.i16')),input_sha256=digest(data/'checks.json'),
  init_sha256=read(data/'initial-source.json')['sha256'],rollout='VAE encode generated frame 8, then use '+('a fresh UMM classification' if tag=='pred' else 'the two engine event classes for the next block'),staging='verified local replica',p0_protocol=digest(base/'DESIGN.md'))
 assert conf==json.loads(compact(conf))
 return conf

class Privileged:
 """This object has no neural network. Only the four categorical events are retained in the table."""
 def __init__(self):
  self.map={}
  for q in roll.manifest():
   if q['split']!='val':continue
   idx=block_key(q)
   assert self.map.setdefault(idx,q['events'])==q['events']
  self.pending=None
 def begin(self,inputs):
  assert self.pending is None
  events=[self.map[block_key(q)]for q in inputs]
  self.pending=[[e[:2]for e in events],[e[2:]for e in events]]
 def current(self,games):
  assert self.pending
  selected=self.pending.pop(0)
  return [to_int(g,w)for g,w in zip(games,selected,strict=True)],selected
 def close(self):
  assert self.pending==[]
  self.pending=None

def route(net,vae,teacher,detector,rs,first,pool,mode0='base',donors=None,verify=False):
 assert mode0=='base'and donors is None
 assert all(set(r)=={'game','rule','actions','image'}for r in rs)
 assert (mode=='oracle')==isinstance(teacher,Privileged)
 if mode=='oracle':teacher.begin(rs)
 out=begin0(net,vae,teacher,detector,rs,first,pool,mode0,donors,verify)
 if mode=='oracle':teacher.close()
 for x,m in out:
  assert m['donor']is None and len(m['events'])==4
  assert (m.get('state_readout')is not None)==(mode=='implicit')
  m['p0']=dict(run=tag,network=from_net[tag],input=mode,privileged=mode=='oracle')
 return out

def hard(teacher,pub,visible,action,donors=None,verify=False):
 assert action=='base'and donors is None
 if mode=='oracle':
  assert isinstance(teacher,Privileged)
  ids,ev=teacher.current([u['game']for u in pub])
 else:
  assert mode=='pred'
  ids,ev=infer(teacher,pub,torch.from_numpy(visible).cuda(),verify)
 x=torch.tensor(ids,dtype=torch.long,device='cuda')
 assert x.shape==(len(pub),2)
 return (x,None),ev,None,None
def stamp(meta,p):
 if 'phase'in meta and 'clips'in meta:
  meta.update(p0=tag,generator=from_net[tag],privileged=mode=='oracle',p0_input=mode,
   native=mode=='implicit',branch='us'if mode!='oracle'else'none',source='engine'if mode=='oracle'else'umm',
   rms_forward_warps={128:1,2048:4,1280:4})
 return stamp0(meta,p)
@torch.no_grad()
def evaluate(*args,**kwargs):
 pin=Fixed()
 try:
  roll.evaluate(*args,**kwargs);pin.verify()
 finally:pin.restore()

def main():
 meta=read(data/'checks.json')
 assert digest(base/'DESIGN.md')==digest(code/'DESIGN.md')==meta['design']
 assert digest(W/'manifest.jsonl')==meta['manifest']and meta['code']==json.loads(compact(plan_def()))
 assert read(data/('initial-source.json'if not is_eval else from_net[tag]+'-source.json'))['bytes']==f.path_of_parent().stat().st_size
 if mode=='oracle':
  roll.restore_source=Privileged
 else:assert not isinstance(roll.restore_source,type)
 if mode!='implicit':
  f.Bank=Bank;f.cfg_for=config;roll.code=hard
 f.restore=restore;f.evaluate=evaluate;roll.rollout_batch=route;roll.savejson=stamp
 if is_eval:f.evaluate_only()
 else:f.train()
if __name__=='__main__':main()
