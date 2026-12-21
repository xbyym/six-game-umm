from paths import *
from blocks import *
from types import MethodType
import torch
def load(path):
 return torch.load(path,map_location='cpu',mmap=True,weights_only=True)
class Norm(nn.Module):
 def __init__(self,w):
  super().__init__();self.register_buffer('w',w)
 def forward(self,x):
  f=x.float()
  return self.w.to(x.dtype)*(f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)
class FF(nn.Module):
 def forward(self,x):return self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))
def raw_layer(i,db):
 layer=nn.Module();layer.self_attn=nn.Module();layer.mlp=FF()
 prefix=f'language_model.model.layers.{i}.'
 state={k[len(prefix):]:db.get_tensor(k) for k in db.keys() if k.startswith(prefix) and 'moe_gen' not in k}
 assert len(state)==14
 for name,v in state.items():
  if 'moe_gen' in name or not name.endswith('.weight'):continue
  key=name[:-7];module,_,short=key.rpartition('.')
  if v.ndim==1:t=Norm(v)
  else:
   with torch.device('meta'):t=nn.Linear(v.size(1),v.size(0),bias=False)
   t.weight=nn.Parameter(v.to(device='cuda',dtype=torch.bfloat16),requires_grad=False)
   if key+'.bias' in state:t.bias=nn.Parameter(state[key+'.bias'].to(device='cuda',dtype=torch.bfloat16),requires_grad=False)
  setattr(layer.get_submodule(module),short,t)
 return layer.cuda().requires_grad_(False)

from full import norm,attention,say,BF
from mixed_data import *
from tokenizers import Tokenizer
from safetensors import safe_open
class Full(nn.Module):
 def __init__(self,states=AUX):
  super().__init__()

  sys.path.insert(0,str(P/'Lance'))
  from modeling.vit.qwen2_5_vl_vit import Qwen2_5_VisionTransformerPretrainedModel,Qwen2_5_VLVisionConfig
  vc=Qwen2_5_VLVisionConfig.from_pretrained(str(P/'models/lance/Qwen2.5-VL-ViT'))
  vc._attn_implementation='sdpa'

  db=safe_open(str(T/'lance.safetensors'),framework='pt',device='cpu')
  self.vision=Qwen2_5_VisionTransformerPretrainedModel(vc)
  self.vision.load_state_dict({k[10:]:db.get_tensor(k) for k in db.keys()if k.startswith('vit_model.')},assign=True)
  for j,blk in enumerate(self.vision.blocks):
   blk.attn.forward=MethodType(attention,blk.attn);blk.attn.maxlen=2116 if j in self.vision.fullatt_block_indexes else 64
  for unit in self.vision.modules():
   if type(unit).__name__=='Qwen2RMSNorm':unit.forward=MethodType(norm,unit)
  self.vision.to('cuda',BF);self.geo={}
  self.words=nn.Embedding.from_pretrained(db.get_tensor('language_model.model.embed_tokens.weight').to('cuda',BF),freeze=False)
  self.event=nn.Parameter(self.words.weight[0].detach().clone())
  self.layers=nn.ModuleList([raw_layer(i,db) for i in range(36)])
  for m in self.layers.modules():
   if isinstance(m,Norm):
    w=m.w;del m.w;m.weight=nn.Parameter(w.to(BF));m.forward=MethodType(norm,m)

  self.norm=nn.RMSNorm(2048,eps=1e-6);self.norm.weight=nn.Parameter(db.get_tensor('language_model.model.norm.weight').to('cuda',BF))
  self.aux=nn.Module()
  self.aux.ctrl=nn.Embedding(6,2048)
  self.aux.head=nn.Linear(2048,NC,bias=False)
  if states:self.aux.state=nn.Linear(2048,NS,bias=False)
  self.aux.to('cuda',BF)
  self.setup()
  self.requires_grad_(True)
  self.mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda');self.std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')
 @torch.no_grad()
 def geometry(self,B):
  v=self.vision;grid=torch.tensor([[1,46,46]]*B,device='cuda')
  ix,cu=v.get_window_index(grid);cu=torch.tensor(cu,device='cuda',dtype=torch.int32).unique_consecutive()
  assert (cu[1:]-cu[:-1]).max()<=64
  emb=v.rot_pos_emb(grid).reshape(B*529,4,-1)[ix].reshape(B*2116,-1).float().repeat(1,2)
  return ix,ix.argsort(),cu,torch.arange(B+1,device='cuda',dtype=torch.int32)*2116,(emb.cos(),emb.sin())
 def vision_features(self,img):
  B=len(img);v=self.vision
  if B not in self.geo:self.geo[B]=self.geometry(B)
  ix,rev,cu,full,pe=self.geo[B]
  img=F.pad(img.permute(0,3,1,2),(2,2,2,2),mode="replicate").permute(0,2,3,1)
  x=((img.float()/255-self.mean)/self.std).to(BF).permute(0,3,1,2)
  x=x[:,:,None].expand(-1,-1,2,-1,-1).reshape(-1,3,2,23,2,14,23,2,14)
  x=x.permute(0,3,6,4,7,1,2,5,8).reshape(B*2116,-1)
  x=v.patch_embed(x).reshape(-1,4,1280)[ix].reshape(-1,1280)
  for j,block in enumerate(v.blocks):x=block(x,cu_seqlens=full if j in v.fullatt_block_indexes else cu,position_embeddings=pe)
  return v.merger(x)[rev].view(B,529,2048)
 @torch.no_grad()
 def setup(self):
  tok=Tokenizer.from_file(str(P/'models/lance/Lance_3B_Video/tokenizer.json'))
  enc=lambda s:tok.encode(s,add_special_tokens=False).ids
  for i,t in enumerate([*V['actions'].values(),'事件']):
   (self.event if i==6 else self.aux.ctrl.weight[i]).copy_(self.words.weight[enc(t)].mean(0))
  fixed=json.load(open('mechanics.json'))
  prefixes=[]
  for g,r in rules:
   a=enc(V['games'][g]+'\n【固定玩法】\n'+'\n'.join(fixed[g])+'\n【创作者规则】\n')
   prefixes.append((a,enc(r+'\n'),enc('每次按键后只报新触发的事件。无事件也可能发生移动。')))
  self.L=L=((max(sum(map(len,p))for p in prefixes)+529+84+7)//8)*8
  self.layouts=[]
  for (g,r),(a,b,c) in zip(rules,prefixes):
   n=len(a+b+c);h=n+529
   pos=torch.zeros(L,3);pos[:n]=torch.arange(n)[:,None]
   y,x=torch.meshgrid(torch.arange(23),torch.arange(23),indexing='ij')
   pos[n:h]=torch.stack([x*0,y,x],-1).reshape(-1,3)+n
   mask=torch.zeros(L,L,dtype=torch.bool);mask[:n,:n]=torch.ones(n,n).tril().bool()
   mask[n:,:h]=True
   for j in range(42):
    i=h+j*2;start=h+(j-6)//6*2
    if j>=6:mask[i:i+2,start:start+2]=True
    mask[i,i]=True;mask[i+1,i:i+2]=True
    pos[i:i+2]=torch.arange(2)[:,None]+n+23+2*int(j>=6)
   freq=1e6**(-torch.arange(0,128,2).float()/128)
   ang=torch.cat([pos[:,k:k+1]*v for k,v in enumerate(freq.split([16,24,24]))],1).repeat(1,2)
   types=[0]*len(a)+[1]*len(b)+[0]*len(c)+[2]*529+[3,4]*42
   self.layouts.append((F.pad(torch.tensor(a+b+c),(0,L-n)),torch.tensor(n),torch.where(mask,0.,-torch.inf)[None],ang.cos()[None],ang.sin()[None],torch.arange(NC)>=len(classes[g]),F.pad(torch.tensor(types),(0,L-len(types)),value=-1)))
  self.layout=[torch.stack(v).to(device='cuda',dtype=BF if v[0].dtype==torch.float32 else v[0].dtype)for v in zip(*self.layouts)]
 def forward(self,img,ri,controls=None,emit=None,kv_sink=None,states=False):
  B=len(img);ids,n,m,c,s,invalid,types=[v[ri] for v in self.layout]
  row=torch.arange(B,device='cuda')[:,None]
  x=self.words(ids);x[row,n[:,None]+torch.arange(529,device='cuda')]=self.vision_features(img)
  idx=n[:,None]+529+torch.arange(0,84,2,device='cuda')
  ctrl=torch.arange(42,device='cuda')%6 if controls is None else controls
  x[row,idx]=self.aux.ctrl(ctrl);x[row,idx+1]=self.event
  for i,l in enumerate(self.layers):
   sink=None if kv_sink is None else lambda k,v:kv_sink(i,k,v,types,idx)
   x=layer_forward(l,x,m,c,s,sink)
   if emit is not None:emit(i,x,types,idx)
  h=self.norm(x[row,idx+1])
  events=self.aux.head(h).float().masked_fill(invalid[:,None],-1e4)
  return (events,self.aux.state(h).float()) if states else events

def load_parent(net,p=None):
 state=load(p or BASE/'umm/best.pt')
 assert state['step']==1000
 weights=state['model']
 old=weights['aux.head.weight']
 assert old.shape==(8,2048)
 with torch.no_grad():
  net.aux.head.weight[:8].copy_(old)
  net.aux.head.weight[8:].mul_(.08).add_(old.float().mean(0).cuda().bfloat16())
 del weights['aux.head.weight']
 report=net.load_state_dict(weights,strict=False)
 assert not report.unexpected_keys and set(report.missing_keys)==({'aux.head.weight','aux.state.weight'} if hasattr(net.aux,'state')else {'aux.head.weight'})
 return net
