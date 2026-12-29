import umm_swan
from logic import *
import fix_fla,checkfla
import torch,torch.distributed as dist
from torch.nn import functional as F
from peft import LoraConfig,get_peft_model
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from qconv import causal
from functools import lru_cache
from PIL import Image
torch.manual_seed(28);rng=np.random.default_rng(220)
dist.init_process_group('nccl',device_id=torch.device('cuda',0))
checkfla.check()
core.lm_head=torch.nn.Identity()
net=get_peft_model(core,LoraConfig(r=16,lora_alpha=32,target_modules=r"model.language_model.layers.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|up_proj|down_proj|gate_proj)",bias='none')).cuda()
base=net.get_base_model().model;lm=base.language_model
for layer in lm.layers:
 if hasattr(layer,'linear_attn'):
  layer.linear_attn.causal_conv1d_fn=causal
  layer.linear_attn.chunk_gated_delta_rule=chunk_gated_delta_rule
pars=[p for p in net.parameters()if p.requires_grad]
for p in pars:p.data=p.data.float()
print('lora',len(pars),sum(p.numel()for p in pars),time.ctime())
def enc(x):return tok.encode(x,add_special_tokens=False)
def single(x):
 v=enc(x);assert len(v)==1
 return v[0]
digits=torch.tensor([single(str(i))for i in range(4)],device='cuda')
prefix=enc('<|im_start|>user\n<|vision_start|>');S=len(prefix);P=64
end=enc('<|im_end|>\n<|im_start|>assistant\n')
grid=torch.tensor([[1,16,16]])
@torch.no_grad()
def cache():
 im=torch.as_tensor(np.stack([np.array(Image.open(out/f'first{i}.png'))for i in range(24)]),device='cuda')
 pix=im.permute(0,3,1,2).float()/127.5-1
 pix=pix.reshape(len(im),3,8,2,16,8,2,16).permute(0,2,5,3,6,1,4,7)
 ix=pix.unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536).bfloat16()
 return base.visual(ix,grid_thw=grid.cuda().expand(len(im),-1).contiguous()).pooler_output.reshape(len(im),P,-1)
visual=cache()
@lru_cache(None)
def tokens(a,b,x,y,style):
 v=enc('<|vision_end|>'+prompt([0,a,b,x,y],style))
 assert len(v)<=153,len(v)
 return prefix+[core.config.image_token_id]*P+v+[single(' ')]*(153-len(v))+end
@lru_cache(None)
def rotary(b,length):
 aa=torch.tensor([tokens(0,0,0,0,0)+[0]*(length-len(tokens(0,0,0,0,0)))]*b)
 pos,_=base.get_rope_index(aa,(aa==core.config.image_token_id).long(),grid.expand(b,-1))
 return lm.rotary_emb(torch.empty(1,dtype=torch.bfloat16,device='cuda'),pos.cuda())
def run(cases,ans,style=0):
 ix=torch.tensor([c[0]for c in cases],device='cuda')
 t=torch.tensor([tokens(*c[1:],style)for c in cases],device='cuda')
 n=ans.shape[1]+1
 t=torch.cat([t,digits[ans]],dim=1)
 x=lm.embed_tokens(t)
 x=torch.cat([x[:,:S],visual[ix],x[:,S+P:]],dim=1)
 rot=rotary(*t.shape)
 for layer in lm.layers:x=layer(x,position_embeddings=rot,attention_mask=None,use_cache=False)
 return F.linear(lm.norm(x[:,-n:]),lm.embed_tokens.weight[digits]).float()
@torch.no_grad()
def evaluate(cases,tag,j,style=0):
 net.eval();res=[]
 for i in range(0,len(cases),40):
  c=cases[i:i+40];a=torch.empty(len(c),0,device='cuda',dtype=torch.long)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   for k in range(4):
    y=run(c,a,style)[:,-1,:2 if k<3 else 4].argmax(-1)
    a=torch.cat([a,y[:,None]],1)
  res.extend(a.tolist())
 gt=np.array([target(c)for c in cases]);res=np.array(res)
 score=(gt==res).mean(0);allok=(gt==res).all(-1).mean()
 print('eval',tag,j,len(cases),score.round(4),round(allok,4),time.ctime(),flush=True)
 umm_swan.log(j, dict(score=score.tolist(),full=allok), f'Eval/{tag}')
 np.savez(out/f'{tag}.npz',cases=cases,pred=res,gt=gt,step=j)
 with open(out/'curve.jsonl','a')as f:print(json.dumps(dict(step=j,tag=tag,n=len(cases),score=score.tolist(),full=allok)),file=f)
 net.train();return score,allok
opt=torch.optim.AdamW(pars,lr=1e-4,fused=True)
umm_swan.start('Qwen3.5-4B-logic-training', dict(architecture='Qwen3.5-4B',dataset='logic',steps=1000,peak_lr=1.1e-4))
dev=chosen([0,1,2,3])[::3]
quick=train[::37]
print('before',time.ctime())
evaluate(dev,'zero',0)
for j in range(1,1001):
 batch=[train[i]for i in rng.integers(len(train),size=16)]
 y=torch.tensor([target(c)for c in batch],device='cuda')
 opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=run(batch,y[:,:-1]);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
 loss.backward()
 torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
 opt.param_groups[0]['lr']=1.1e-4*min(j/18,1)*max(.25,min(180/j,1))
 opt.step()
 if j<=3 or j%10==0:umm_swan.train(j, loss, opt, None)
 if j<4 or j%20==0:print(j,round(loss.item(),5),round(torch.cuda.max_memory_allocated()/1e9,2),time.ctime(),flush=True)
 if j%100==0:
  _,s=evaluate(quick,'fitting',j)
  _,d=evaluate(dev,'dev',j)
  net.save_pretrained(out/'weights'/'qwen',save_embedding_layers=False)
  if s>=.98 and d>=.96 or j==1000:
   sc,_=evaluate(chosen([4,5,8,9,10,11,12,13,14,15]),'held',j)
   if sc[-1]>.96:
    (R/'pass').write_text(str(j))
    for tag,group in [('layout',range(16,20)),('view',range(20,24)),('demo',[0,1,2,3,6,7])]:evaluate(chosen(group),tag,j)
    evaluate(chosen([4,5,16,17,20,21]),'reword',j,1)
    evaluate(train[::5],'seen',j)
    break
dist.destroy_process_group()
