"""Equal update experiment. Resume weights at 5K, fresh AdamW, same global sample and noise stream."""
from conditioning import *
import generative as ev,baseline as pure
from genopt import GenOpt
from datafeed import Bank
from minibatch import TOTAL,LOCAL,CLIPS,FRESH,REPLAY
from rollout import evaluate,finish_scores,done,tag_of
from datetime import timedelta
import torch.distributed as dist
import math,shutil,gc
rank=int(os.environ.get('LOCAL_RANK','0'))
job=root.name
model=pure if which=='pure' else ev
scratch=T/'training'/job
parent_name=os.getenv('PARENT','pure5k')
three=os.getenv('WORLD3D')=='1'
tiny=os.getenv('TINY')=='1'
def info(*args):
 if not rank:print(time.strftime('%F %T'),*args,flush=True)
def initialize():
 torch.cuda.set_device(rank);torch.set_num_threads(2);torch.manual_seed(15011)
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=90))
 assert dist.get_world_size()==6
 for p in (root,scratch,root/'metrics',root/'records'):p.mkdir(exist_ok=True,parents=True)
def path_of_parent():
 path=Path(os.environ.get('GEN_PARENT',str(BASE/parent_name/'step-005000.pt')))
 assert path.exists(),path
 return path
def read_initial(path):
 # Keep the canonical parent in config.json even when opening a verified immutable mirror.
 if os.getenv('REAL_STAGE')=='1' and path.is_relative_to(Path(os.environ['SAVE2'])/'three'):
  from reporting.stage_final import lookup
  return load(lookup(path))
 return load(path)
def restore(path):
 with torch.device('cuda'):net=model.Video()
 net=net.bfloat16()
 obj=read_initial(path);weights=obj['model']
 assert not hasattr(net.head,'path') and not hasattr(net.head,'event') and not hasattr(net.head,'person')
 if which=='pure':
  p='head.rule_embedding.weight';orig=weights[p];n=net.head.rule_embedding.weight.size(0)
  if len(orig)!=n:
   assert orig.shape==(72,32)and n==95
   weights[p]=torch.cat([orig,orig[1:].float().mean(0,keepdim=True).to(BF).expand(n-len(orig),-1)],0)
   assert torch.equal(orig,weights[p][:72])
   info('retained all 71 token ids. 23 additional A pieces initialized to the mean non-padding vector')
 net.load_state_dict(weights,strict=True)
 assert (hasattr(net.layers[0],'bridge'))==(not native and which!='pure')
 for p in net.parameters():assert p.dtype==BF
 info('parent',path,obj['step'],'source',which,TASK,'native',native,'world3d',three,'npars',sum(p.numel()for p in net.parameters()))
 return net
def cfg_for(net,opt,bank,micro,accum,total,start):
 path=path_of_parent();ck=read_initial(path)
 cfg=dict(ck['config'])
 meta=Path(os.environ['SAVE2'])/'data'/f'sampler-{TOTAL}.json'
 if three:meta=S/'data'/('sampler-tiny.json'if tiny else'sampler-full.json')
 cfg.update(sampler_policy='96 clips from the same pool of 100 per update' if tiny else ('shuffled full epochs'if TOTAL==192 else 'independent without replacement'),index_sha256=json.load(open(meta))['sha256'] if meta.exists()else None)
 cfg.update(parent_global_batch=ck['config']['global_batch'],wan_full=os.getenv('WAN_FULL','0')=='1',init=str(path),parent=parent_name,parent_step=ck['step'],parameters=sum(opt.counts.values()),seed=15011,global_batch=TOTAL,global_clips=CLIPS,accum=accum,micro=micro,steps=start+total,additional_updates=total,training_start=start,blocks=2*(len(bank.fresh)+len(bank.old)),full=len(bank.fresh)+len(bank.old),replay=len(bank.old),fresh=len(bank.fresh),tiny=100 if tiny else 0,sampler=f"{FRESH}+{REPLAY}" if len(bank.old)else str(CLIPS),external_event_input=False,external_state_input=False,world3d=three,teacher_forcing=True,closed_loop=True,source=hashlib.sha256((out/'manifest.jsonl').read_bytes()).hexdigest(),source_name=which,understanding_branch=None if which=='pure'else TASK,view='direct_text'if which=='pure'else mask,native_kv=native,lr=[x*.3 for x in opt.rates],warmup=100,weight_decay=.01,optimizer='fresh AdamW',auxiliary_state_loss_in_understanding=bool(AUX),generator_state_loss=False,attention='bidirectional within each of two consecutive action pairs',fused_sw=os.getenv('FUSE_SW','1')=='1',fused_rotation=os.getenv('FUSE_ROPE','1')=='1')
 if which=='pure':
  cfg.update(rule='64 subword slots, retain the original 71 ids, append 23 A-only pieces with mean initialization',base_readonly='fixed Wan VAE and tokenizer')
 else:
  cfg.update(base_readonly=('UMM post-RoPE K/V' if native else 'fixed 128-D projection of layer hidden states')+' and frozen Wan VAE',understanding_step=json.load(open(S/TASK/'done.json'))['selected'])
 if three:
  cfg.update(frozen_event_positions=0 if which=='pure'else 2,
             frozen_visual_positions=0 if which=='pure'or event_only else 400 if which=='q27'else 529)
 assert cfg['tokens']['total']==310 and cfg['resolution']==640 and cfg['patch']==4 and cfg['global_clips']==CLIPS
 return cfg
def save_optim(opt,step,cfg):
 sub=scratch/str(step%1000);sub.mkdir(exist_ok=True,parents=True)
 atomic(dict(step=step,opt=opt.opt.state_dict(),master=[p.detach().cpu()for p in opt.params]),sub/f'{rank}.pt')
 dist.barrier()
 if not rank:
  for i in range(6):assert load(sub/f'{i}.pt')['step']==step
  savejson(dict(step=step,cfg=cfg),scratch/'resume.json')
 dist.barrier()
def resume(opt,cfg):
 meta=json.loads((scratch/'resume.json').read_text());step=meta['step']
 for k,v in cfg.items():
  if k not in ('micro','accum'):assert meta['cfg'][k]==v,(k,v,meta['cfg'].get(k))
 state=load(scratch/str(step%1000)/f'{rank}.pt');assert state['step']==step
 opt.opt.load_state_dict(state['opt'])
 with torch.no_grad():
  for (flat,ps,p),m in zip(opt.shards,state['master']):
   p.copy_(m);dist.all_gather_into_tensor(flat,p.bfloat16())
 info('restored local optimizer',step)
 return step
def publish(obj,label):
 tmp=root/(label+'.tmp');path=root/(label+'.pt')
 torch.save(obj,tmp)
 assert load(tmp)['step']==obj['step']
 tmp.replace(path)
 print(time.ctime(),'published',path,flush=True)
def stage(opt,device):
 for state in opt.opt.state.values():
  for k,v in state.items():
   if torch.is_tensor(v)and k!='step':state[k]=v.to(device)
 for p in opt.params:p.data=p.data.to(device)
 gc.collect();torch.cuda.empty_cache()
def evaluate_at(net,step,final,rank,jobs,opt,writer,last,cfg):
 label=f'step-{step:06}'
 snap=None
 if not rank:
  if last:last.result()
  snap=writer.submit(publish,dict(step=step,model={k:v.detach().cpu()for k,v in net.state_dict().items()},config=cfg),label)
 save_optim(opt,step,cfg)
 dist.barrier();torch.cuda.empty_cache()
 if which=='q27':stage(opt,'cpu')
 phases=(['tiny','fast']if tiny else (['fast','val','testA','testB','testC','keys']+([] if three else ['test','special']))if final else ['fast'])
 # In this distribution, the privileged training control only runs validation.
 if cfg.get('p0_training')=='oracle':phases=[p for p in phases if p in ('fast','val')]
 evaluate(net,step,rank,phases,score_jobs=jobs)
 if which=='q27' and not final:stage(opt,'cuda')
 net.train();gc.collect();torch.cuda.empty_cache()
 return snap
def train():
 initialize();micro=int(os.getenv('GEN_MICRO','32'))
 assert LOCAL%micro==0
 accum=LOCAL//micro;origin=int(os.getenv('GEN_ORIGIN','5000'))
 total=int(os.getenv('GEN_UPDATES','5000'));end=origin+total
 net=restore(path_of_parent()).train()
 jobs=[]
 if not tiny:
  # Include a matched zero-update observation on the same validation cases.
  # Keep the launcher RNG bit-identical to training without the observation.
  with torch.random.fork_rng(devices=[rank]):
   evaluate(net,origin,rank,['fast'],score_jobs=jobs)
  net.train();gc.collect();torch.cuda.empty_cache()
 opt=GenOpt(net,rank)
 bank=Bank(micro,tiny)
 cfg=cfg_for(net,opt,bank,micro,accum,total,origin)
 if not rank:
  savejson(cfg,root/'config.json')
  if which=='pure':savejson(pure.alphabet(),root/'text-vocab.json')
 step=resume(opt,cfg)if (scratch/'resume.json').exists()else origin
 info('start',step,end,cfg['global_batch'],'micro',micro,'accum',accum,'layers',len(net.layers),'lr',cfg['lr'])
 assert origin<=step<=end
 torch.cuda.reset_peak_memory_stats()
 writer=ThreadPoolExecutor(1);last=None
 if step>origin:
  last=evaluate_at(net,step,step==end,rank,jobs,opt,writer,last,cfg)
 bank.start(step,end,rank)
 t=time.time();prev=step
 io=0.
 while step<end:
  step+=1;relative=step-origin
  stats=torch.zeros(3,device='cuda')
  g=torch.Generator(device='cuda').manual_seed(step*31+rank)
  all_t=torch.rand(LOCAL,generator=g,device='cuda')
  noise=torch.randn((LOCAL,2,40,40,48),generator=g,device='cuda')*.1
  for i in range(accum):
   sl=slice(i*micro,(i+1)*micro)
   a=time.monotonic();inputs=bank.batch();io+=time.monotonic()-a
   loss,video,local=model.objective(net,inputs,(all_t[sl],noise[sl]))
   loss.backward();stats+=torch.stack([loss.detach(),video,local])
   del loss,video,local,inputs
  factor=.30*min(1,relative/100)*(.10+.90*.5*(1+math.cos(math.pi*relative/total)))
  norm,_=opt.step(factor,accum=accum)
  if relative<=5 or step%10==0:
   values=torch.cat([stats/accum,norm.reshape(1)]);dist.all_reduce(values)
   v=(values/6).tolist();assert all(map(math.isfinite,v))
   dt=time.time()-t
   d=dict(step=step,relative=relative,loss=v[0],video=v[1],local=v[2],grad=v[3],sec=dt/(step-prev),io_wall=io/(step-prev),peak=torch.cuda.max_memory_allocated()/1e9,batch=micro,accum=accum,global_batch=TOTAL,time=time.strftime('%F %T'))
   info(job,step,*[round(x,5)for x in v],round(d['sec'],3),round(d['io_wall'],3),round(d['peak'],2))
   if not rank:
    with open(root/'train.jsonl','a')as f:print(json.dumps(d),file=f)
   prev=step;t=time.time();io=0.
  if relative%500==0 or step==end:
   last=evaluate_at(net,step,step==end,rank,jobs,opt,writer,last,cfg)
   prev=step;t=time.time()
 bank.close()
 if last:last.result()
 writer.shutdown()
 if not rank:finish_scores(jobs)
 dist.barrier()
 if not rank:
  assert load(root/f'step-{end:06}.pt')['step']==end
  savejson(dict(step=step,updates=total,source=which,branch=TASK,finished=time.strftime('%F %T')),root/'finished.json')
  info('train complete',job)
 dist.destroy_process_group()
def evaluate_only():
 initialize();jobs=[]
 ceiling=os.getenv('CEILING')=='1'
 p=path_of_parent() if not ceiling else None
 step=0 if ceiling else load(p)['step']
 net=restore(p).requires_grad_(False).eval()if not ceiling else None
 phases=os.environ.get('PHASES','check,testB,testC,testA').split(',')
 modes=os.environ.get('MODES','base').split(',')
 evaluate(net,step,rank,phases,modes=modes,score_jobs=jobs,ceiling=ceiling)
 if not rank:finish_scores(jobs)
 dist.barrier()
 if not rank:
  # Supplementary evaluations of an immutable parent get an independent receipt.
  marker='keys-complete.json'if phases==['keys']else 'eval-complete.json'
  savejson(dict(step=step,phases=phases,modes=modes,finished=time.strftime('%F %T')),root/marker)
 dist.destroy_process_group()
if __name__=='__main__':
 if sys.argv[-1]=='eval':evaluate_only()
 else:train()
