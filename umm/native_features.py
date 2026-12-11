"""Cache frozen native prefixes on GT RGB, rules and the causally available actions."""
import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from runtime_paths import PROJECT, RUNTIME, MODELS, OUTDIR

WORK = RUNTIME / 'understanding'
IMAGES = RUNTIME / 'images'
RAW = RUNTIME
QBASE = RUNTIME / 'qwen'
LBASE = OUTDIR / 'lance-base-004608'
WORDS={'stay':'原地','wait':'等待','up':'向上','down':'向下','left':'向左','right':'向右','none':'','use_item':'使用道具','interact':'交互'}

DIRECTIONS={'left':(-1,0),'right':(1,0),'up':(0,-1),'down':(0,1),'wait':(0,0),'stay':(0,0)}

def phrases(x):
    return tuple(WORDS[a['move']]+WORDS[a['button']] for a in x['actions'])

def store(obj,path):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    os.replace(tmp,path)

class Qwen:
    def __init__(self, device='cuda'):
        self.device=torch.device(device)
        sys.path.insert(0,str(QBASE/'action-events-epoch-3'))
        import backbone as bk
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
        self.proc=AutoProcessor.from_pretrained(QBASE/'step-004032',local_files_only=True)
        self.core=Qwen3_5ForConditionalGeneration.from_pretrained(QBASE/'step-004032',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
        self.lm=self.core.model.language_model
        self.vision=self.core.model.visual
        self.core.lm_head=nn.Identity()
        self.core.requires_grad_(False).to(self.device)
        if self.device.type=='cuda':
            for block in self.vision.blocks:block.attn.forward=MethodType(bk.attention,block.attn)
        if self.device.type=='cuda' and self.lm.layers[0].linear_attn.chunk_gated_delta_rule.__name__=='torch_chunk_gated_delta_rule':
            with torch.inference_mode(False),torch.enable_grad(): fast=bk.accelerated_delta()
            for block in self.lm.layers:
                if hasattr(block,'linear_attn'):block.linear_attn.chunk_gated_delta_rule=fast
        self.last=self.lm.layers[-1]
        self.img_id=self.core.config.image_token_id
        self.last.post_attention_layernorm.register_forward_pre_hook(self.capture)
    def capture(self,module,args):
        self.pre=args[0]
    def images(self,paths):
        imgs=[]
        for p in paths:
            with Image.open(p) as im:imgs.append(im.convert('RGB').copy())
        return self.observations(imgs)
    def observations(self,images):
        imgs=[im.resize((384,384),Image.Resampling.LANCZOS) for im in images]
        x=self.proc.image_processor(images=imgs,do_resize=False,return_tensors='pt').to(self.device)
        return self.vision(x.pixel_values.bfloat16(),grid_thw=x.image_grid_thw,return_dict=True).pooler_output.reshape(len(imgs),144,-1)
    @lru_cache(4096)
    def template(self,rule,a,b):
        tok=self.proc.tokenizer
        image='<|vision_start|>'+'<|image_pad|>'*144+'<|vision_end|>'
        first=tok.encode('<|im_start|>user\n当前'+image+'\n规则：'+rule+'\n逐步判断角色操作了什么机关，新发生什么事件。\n第1步：'+a+'。事件',add_special_tokens=False)
        ids=torch.tensor(first+tok.encode('\n第2步：'+b+'。事件',add_special_tokens=False))
        pos,_=self.core.model.get_rope_index(ids[None],(ids==self.img_id).long()[None],torch.tensor([[1,24,24]]))
        return ids,pos[:,0],(len(first)-1,len(ids)-1)
    def slots(self,rows,vis,padded_length=None):
        items=[self.template(x['rule'],*phrases(x)) for x in rows]
        size=max(len(ids) for ids,p,e in items)
        if padded_length is not None:
            if padded_length < size:
                raise ValueError('Padded length is shorter than the longest Qwen input.')
            size=padded_length
        ids=torch.stack([F.pad(i,(0,size-len(i))) for i,p,e in items]).to(self.device)
        pos=torch.stack([F.pad(p,(0,size-len(i))) for i,p,e in items],1).to(self.device)
        h=self.lm.embed_tokens(ids).masked_scatter((ids==self.img_id).unsqueeze(-1),vis)
        rope=self.lm.rotary_emb(h,pos)
        mask=torch.ones(size,size,device=self.device,dtype=torch.bool).tril()[None,None]
        for block in self.lm.layers:
            h=block(h,position_embeddings=rope,attention_mask=mask if block.layer_type=='full_attention' else None,use_cache=False)
        ends=torch.tensor([e for _,_,e in items],device=self.device)
        return self.pre[torch.arange(len(rows),device=self.device)[:,None],ends]
    def tail(self):
        return {'mlp':self.last.mlp.state_dict(),'scale':self.last.post_attention_layernorm.weight.float()+1.,'outscale':self.lm.norm.weight.float()+1.}

class Lance:
    def __init__(self):
        import model_games as mg
        from tokenizers import Tokenizer
        c=mg.Qwen2Config.from_json_file(str(mg.PUBLIC/'llm_config.json'))
        c.qk_norm=c.qk_norm_und=c.qk_norm_gen=True;c.freeze_und=False
        self.tok=Tokenizer.from_file(str(mg.PUBLIC/'tokenizer.json'))
        vc=mg.Qwen2_5_VLVisionConfig.from_pretrained(str(MODELS/'Qwen2.5-VL-ViT'))
        vc._attn_implementation='flash_attention_2'
        snaps=[torch.load(LBASE/f'rank-{i}.pt',map_location='cpu',weights_only=True,mmap=True) for i in range(6)]
        def flat(key):
            key='_fsdp_wrapped_module.'+key+'_flat_param'
            return torch.cat([s['model'][key] for s in snaps])
        def restore(module,key,skip_gen=False):
            vals=flat(key+'._fsdp_wrapped_module.')
            offset=0
            for name,p in list(module.named_parameters()):
                count=p.numel()
                if not skip_gen or 'moe_gen' not in name:
                    sub,_,n=name.rpartition('.')
                    setattr(module.get_submodule(sub),n,nn.Parameter(vals[offset:offset+count].reshape(p.shape).to(device='cuda',dtype=torch.bfloat16),requires_grad=False))
                offset+=count
            assert 0<=len(vals)-offset<6,(key,len(vals),offset)
            return module.eval()
        self.vision=restore(mg.Qwen2_5_VisionTransformerPretrainedModel(vc),'vision')
        # Nonpersistent rotary frequencies are constructed on the CPU.
        self.vision.cuda()
        self.layers=[]
        for i in range(c.num_hidden_layers):
            with torch.device('meta'): layer=mg.Qwen2MoTDecoderLayer(c,i)
            self.layers.append(restore(layer,f'layers.{i}',True))
        with torch.device('meta'): words=nn.Embedding(c.vocab_size,c.hidden_size)
        self.words=restore(words,'words')
        root=flat('');self.event=root[:c.hidden_size].cuda().bfloat16()
        self.outscale=root[c.hidden_size:2*c.hidden_size].cuda()
        self.last=self.layers[-1]
    def images(self,paths):
        arr=np.stack([np.array(Image.open(p).convert('RGB')) for p in paths])
        x=torch.from_numpy(arr).cuda().permute(0,3,1,2).float()/255
        x=F.interpolate(x,(336,336),mode='bicubic',align_corners=False,antialias=True)
        x=(x-x.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None])/x.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        x=x[:,:,None].expand(-1,-1,2,-1,-1).reshape(-1,3,2,12,2,14,12,2,14)
        x=x.permute(0,3,6,4,7,1,2,5,8).reshape(len(paths)*576,-1)
        return self.vision(x,torch.tensor([[1,24,24]]*len(paths),device='cuda')).reshape(len(paths),144,-1)
    @lru_cache(4096)
    def template(self,r,a,b):
        groups=[self.tok.encode(t,add_special_tokens=False).ids for t in (r,'动作：'+a,'事件','动作：'+b,'事件')]
        ids=sum(groups,[])
        g=sum(([j+1]*len(z) for j,z in enumerate(groups)),[])
        end=(sum(map(len,groups[:3]))-1,len(ids)-1)
        return torch.tensor(ids),torch.tensor(g),torch.tensor(end)
    def slots(self,rows,vis):
        items=[self.template(x['rule'],*phrases(x)) for x in rows];B=len(rows)
        n=max(len(i) for i,g,e in items)
        ids=torch.stack([F.pad(i,(0,n-len(i))) for i,g,e in items]).cuda()
        g=torch.stack([F.pad(j,(0,n-len(j)),value=7) for i,j,e in items]).cuda()
        ends=torch.stack([e for i,g,e in items]).cuda()
        vec=self.words(ids);vec[torch.arange(B,device='cuda')[:,None],ends]=self.event
        x=torch.cat((vis,vec),1); g=F.pad(g,(144,0)); mask=(g[:,:,None]>=g[:,None,:])&(g[:,None,:]!=7)
        axis=torch.arange(12,device='cuda');y,u=torch.meshgrid(axis,axis,indexing='ij')
        start=torch.stack([torch.zeros_like(u),y,u],-1).reshape(144,3)
        coords=torch.cat((start,torch.arange(18,18+n,device='cuda')[:,None].expand(-1,3)))
        f=1e6**(-torch.arange(0,128,2,device='cuda').float()/128)
        angle=torch.cat([coords[:,i:i+1]*s for i,s in enumerate(f.split([16,24,24]))],1).repeat(1,2)
        cos,sin=angle.cos().bfloat16(),angle.sin().bfloat16()
        def rot(t):
            l,r=t.chunk(2,-1)
            return t*cos+torch.cat((-r,l),-1)*sin
        for i,layer in enumerate(self.layers):
            layer_device=layer.input_layernorm.weight.device
            if x.device!=layer_device:
                x=x.to(layer_device);mask=mask.to(layer_device);cos=cos.to(layer_device);sin=sin.to(layer_device)
            v=layer.input_layernorm(x);att=layer.self_attn
            def project(p,n):return p(v).reshape(B,-1,n,128).transpose(1,2)
            q=rot(att.q_norm(project(att.q_proj,16)));k=rot(att.k_norm(project(att.k_proj,2)))
            z=F.scaled_dot_product_attention(q,k.repeat_interleave(8,1),project(att.v_proj,2).repeat_interleave(8,1),attn_mask=mask[:,None])
            x=x+att.o_proj(z.transpose(1,2).reshape_as(x))
            if i==len(self.layers)-1:break
            x=x+layer.mlp(layer.post_attention_layernorm(x))
        return x[torch.arange(B,device=x.device)[:,None],ends.to(x.device)+144]
    def tail(self):
        return {'mlp':self.last.mlp.state_dict(),'scale':self.last.post_attention_layernorm.weight.float(),'outscale':self.outscale}

def main():
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('rank',type=int);p.add_argument('--world',type=int,default=3);p.add_argument('--batch',type=int,default=8);args=p.parse_args()
    torch.set_num_threads(2)
    dest=WORK/args.model;dest.mkdir(exist_ok=True)
    net=(Lance if args.model=='lance' else Qwen)()
    with torch.no_grad():
        if args.rank==0:store({k:({n:t.cpu() for n,t in v.items()} if isinstance(v,dict) else v.cpu()) for k,v in net.tail().items()},dest/'native_tail.pt')
        for split in ('train','val','test'):
            # Only the three input fields enter preprocessing, including for the sealed test.
            rows=[json.loads(l)['input'] for l in (WORK/(split+'.jsonl')).open()]
            byimage={}
            for x in rows:
                bucket=byimage.setdefault(x['image'],{})
                bucket[(x['rule'],*phrases(x))]=x
            names=sorted(byimage)[args.rank::args.world];folder=dest/split;folder.mkdir(exist_ok=True)
            root=WORK if split=='test' else IMAGES
            for j in range(0,len(names),32):
                f=folder/f'{args.rank}-{j:05d}.pt'
                if f.is_file():continue
                paths=names[j:j+32]
                vv=torch.cat([net.images([root/n for n in paths[z:z+args.batch]]) for z in range(0,len(paths),args.batch)])
                cases=[(i,key,x) for i,name in enumerate(paths) for key,x in byimage[name].items()]
                slots=[]
                for z in range(0,len(cases),args.batch):
                    batch=cases[z:z+args.batch]
                    slots.append(net.slots([x for i,k,x in batch],vv[[i for i,k,x in batch]]).cpu())
                store(dict(images=paths,visual=vv.cpu(),keys=[(paths[i],*k) for i,k,x in cases],slots=torch.cat(slots)),f)
                if j%256==0: print(split,j,len(names),flush=True)
            print('finished',split,flush=True)
if __name__=='__main__':main()
