import umm_swan
"""Lance_3B_Video native layers with first-frame / white-video prefix, generation expert LoRA."""
import os,time,math,json
from pathlib import Path
import torch,torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from qwen2_navit import Qwen2MoTDecoderLayer,Qwen2Config,Qwen2RMSNorm
from modeling_utils import TimestepEmbedder
from peft import inject_adapter_in_model,LoraConfig
base=Path('/tmp/realwm/lance')
weights=base/'weights'
anchored=os.getenv('ANCHOR')=='1'
out=Path('lance_anchor' if anchored else 'lance_video');out.mkdir(exist_ok=True)
D=torch.bfloat16
class MaskList(list):
 def to(self,device):return self
class LancePrefix(nn.Module):
 def __init__(self):
  super().__init__()
  c=Qwen2Config.from_json_file(str(weights/'llm_config.json'))
  c.qk_norm=c.qk_norm_und=c.qk_norm_gen=True
  c.freeze_und=False
  self.layers=nn.ModuleList()
  with safe_open(str(weights/'model.safetensors'),framework='pt')as f:
   def load(m,pre):
    m.load_state_dict({k:f.get_tensor(pre+'.'+k).to(D) for k in m.state_dict()},assign=True)
    return m
   for i in range(c.num_hidden_layers):
    with torch.device('meta'):m=Qwen2MoTDecoderLayer(c,i)
    self.layers.append(load(m,f'language_model.model.layers.{i}'))
   self.norm=load(Qwen2RMSNorm(c.hidden_size,eps=c.rms_norm_eps),'language_model.model.norm_moe_gen')
   self.time=load(TimestepEmbedder(c.hidden_size),'time_embedder').float()
   self.inp=load(nn.Linear(48,c.hidden_size),'vae2llm')
   self.output=load(nn.Linear(c.hidden_size,48),'llm2vae')
   pos=f.get_tensor('latent_pos_embed.pos_embed').view(-1,64,64,2048)[:3,:12,:20]
   self.register_buffer('pos',pos[[0,1,2,1,2]].to(D),persistent=False)
  coords=torch.cartesian_prod(torch.tensor([0,-2,-1,1,2]),torch.arange(12),torch.arange(20))
  freq=1e6**(-torch.arange(0,128,2).float()/128)
  a=torch.cat([coords[:,i:i+1]*v for i,v in enumerate(freq.split([16,24,24]))],1).repeat(1,2)
  self.register_buffer('angle',a,persistent=False)
  bias=torch.zeros(1200,1200,dtype=D)
  bias[:240,240:]=-torch.inf
  bias[:720,720:]=-torch.inf
  self.register_buffer('bias',bias,persistent=False)
  self.requires_grad_(False)
  inject_adapter_in_model(LoraConfig(r=16,lora_alpha=32,bias='none',target_modules=r'.*(?:[qkvo]_proj_moe_gen|mlp_moe_gen\.(?:up|down|gate)_proj)$'),self)
  for p in self.parameters():
   if p.requires_grad:p.data=p.data.float()
 def forward(self,first,cond,noisy,t):
  b=len(t)
  times=torch.stack((0*t,0*t,0*t,t,t),1)
  temb=self.time(times.flatten()).to(D).view(b,5,1,1,2048)
  x=(self.inp(torch.cat((first,cond,noisy),1).to(D))+temb+self.pos).reshape(-1,2048)
  gen=torch.arange(len(x),device=x.device);und=gen[:0]
  masks=MaskList([self.bias]*b)
  a=self.angle.repeat(b,1)
  rope=(a.cos().to(D),a.sin().to(D))
  for layer in self.layers:
   x=layer(x,[1200]*b,masks,rope,und,gen,mode_forward='validation')
  y=x.view(b,5,12,20,2048)[:,3:]
  return self.output(self.norm(y)).float()
from functools import lru_cache
@lru_cache(2)
def static_z(folder):return torch.load(base/(folder+'_first.pt'),weights_only=True).cuda().float()
def source_latent(noise,folder,ids):
 return .75*static_z(folder)[ids]+.50*noise if anchored else noise
def batch(folder,ids):
 items=[torch.load(base/folder/f'{i:04}.pt',weights_only=True,map_location='cpu')for i in ids]
 return tuple(torch.stack([e[k]for e in items]).cuda().float()for k in ('first','control','z'))
def init():
 torch.manual_seed(499)
 print('loading',time.ctime())
 net=LancePrefix()
 params=[p for p in net.parameters()if p.requires_grad]
 print('model',sum(p.numel()for p in net.parameters()),'lora',len(params),sum(p.numel()for p in params),time.ctime())
 assert len(params)==36*7*2
 while torch.cuda.mem_get_info()[0]<64*1024**3 and not os.getenv('SMOKE'):time.sleep(3)
 return net.cuda(),params
@torch.no_grad()
def sample(net,f,c,noise,n=12):
 z=noise.clone()
 for i in range(n,0,-1):
  t=z.new_full((len(z),),i/n)
  z=z-net(f,c,z,t)/n
 return z
@torch.no_grad()
def test(net,s):
 f,c,z=batch('val',[0,10,20,30,40,50])
 g=torch.Generator(device='cuda').manual_seed(223)
 noise=torch.randn(z.shape,device='cuda',generator=g)
 noise=source_latent(noise,'val',[0,10,20,30,40,50])
 def score(c):
  pred=sample(net,f,c,noise,8)
  return round(float((pred-z).abs().mean()),5)
 d=dict(step=s,proxy=score(c),swapped=score(c.roll(1,0)),copy=round(float((z-f).abs().mean()),5))
 print('VAL',d,time.ctime())
 with (out/'history.jsonl').open('a')as a:print(json.dumps(d),file=a)
 umm_swan.log(s, d)
def train():
 net,params=init()
 if anchored:
  st=load_file('lance_video/adapter.safetensors')
  assert set(st)=={k for k,p in net.named_parameters() if p.requires_grad}
  net.load_state_dict(st,strict=False)
 opt=torch.optim.AdamW(params,lr=7e-5,weight_decay=.01,fused=True)
 B=int(os.getenv('BS','3'));N=int(os.getenv('STEPS','600'))
 umm_swan.start('Lance-real-lance_proxy', dict(architecture='Lance',dataset='real',steps=N,batch=B,peak_lr=7e-5))
 seed=torch.Generator().manual_seed(997+int(anchored))
 ids=[]
 print('train start',time.ctime())
 if not os.getenv('SMOKE'):test(net,0)
 total=0.
 for s in range(1,N+1):
  if len(ids)<B:ids+=torch.randperm(420,generator=seed).tolist()
  shot_ids=ids[:B];del ids[:B]
  f,c,z=batch('trainclean',shot_ids)
  noise=source_latent(torch.randn_like(z),"trainclean",shot_ids);t=torch.randn(B,device=z.device).sigmoid()
  x=torch.lerp(z,noise,t[:,None,None,None,None])
  y=net(f,c,x,t)
  loss=(y-noise+z).square().mean()
  loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
  if s==1: print('grad tensors',sum(p.grad is not None for p in params))
  opt.param_groups[0]['lr']=7e-5*min(s/25,1)*(.25+.75*math.cos(s/N*math.pi/2))
  opt.step();opt.zero_grad(set_to_none=True)
  if s<=3 or s%10==0:umm_swan.train(s, loss, opt, grad)
  total+=float(loss)
  if s<=3 or s%20==0:print(s,round(float(loss),6),round(float(grad),4),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime())
  if s%100==0:
   print('avg',s,total/100);total=0.
   test(net,s)
   save_file({k:v.detach().cpu()for k,v in net.named_parameters()if v.requires_grad},out/'latest.tmp')
   (out/'latest.tmp').replace(out/'adapter.safetensors')
 print('DONE',time.ctime())
if __name__=='__main__':train()
