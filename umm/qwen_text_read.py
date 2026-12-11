"""Reread the current rule and available controls alongside native Qwen event states."""
from functools import lru_cache
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from native_features import QBASE,phrases
from train_understanding import Grounded,Data

class TextData(Data):
    def __init__(self,model,split,labels):
        super().__init__(model,split,labels)
        ck=QBASE/'step-004032'
        tok=Tokenizer.from_file(str(ck/'tokenizer.json'))
        # Gather only the few hundred input vocabulary entries needed here.
        with safe_open(str(ck/'model.safetensors'),framework='pt') as f:
            words=f.get_slice('model.language_model.embed_tokens.weight')
            @lru_cache(8192)
            def emb(i):return words[i:i+1].float()[0]
            @lru_cache(8192)
            def vector(text):
                words=torch.stack([emb(i) for i in tok.encode(text,add_special_tokens=False).ids])
                return F.normalize(words,dim=-1).mean(0).bfloat16()
            mapping={};additional=[]
            indices=[]
            for r in self.rows:
                x=r['input'];a,b=phrases(x);k=x['rule'],a,b
                if k not in mapping:
                    mapping[k]=len(additional);rv,av,bv=map(vector,k)
                    additional.append(torch.stack((torch.stack((rv,torch.zeros_like(av),av)),torch.stack((rv,av,bv)))))
                indices.append(mapping[k])
        self.reads=torch.stack(additional).cuda();self.read_ids=torch.tensor(indices,device='cuda')
    def batch(self,i):
        h,v,*labels=super().batch(i)
        return (h,self.reads[self.read_ids[i.cuda()]]),v,*labels

class TextGrounded(Grounded):
    def __init__(self,native,E,K):
        super().__init__(native,E,K);dim=self.up_proj.in_features
        self.word=nn.Sequential(nn.LayerNorm(dim,elementwise_affine=False),nn.Linear(dim,80),nn.GELU())
        self.query=nn.Sequential(nn.Linear(256+240,256),nn.GELU(),nn.Linear(256,4*128))
        self.key=nn.Linear(128,128,bias=False)
        self.read=nn.Sequential(nn.Linear(256+K*16+240+4*128,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,E+6))
    def event_hidden(self,h):
        def norm(x,scale):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)*scale).to(h.dtype)
        z=norm(h,self.scale)
        return norm(h+self.down_proj(F.silu(self.gate_proj(z))*self.up_proj(z)),self.outscale)
    def forward(self,input_h,pixels,rune):
        h,reads=input_h
        native=self.event_hidden(h)
        v=self.patch(pixels).transpose(1,2).reshape(-1,128,12,12).contiguous()
        v=v+self.conv(v);b=h.size(0);sp=v.flatten(2).transpose(1,2)
        heat=self.heat(v).flatten(2).float()
        offs=self.offset(v).reshape(b,self.k,2,144).transpose(-1,-2).float().sigmoid()
        prob=heat.softmax(-1);xy=(prob[...,None]*(self.grid+offs)).sum(-2)/12.
        features=prob.to(v.dtype)@sp
        local=self.local(torch.cat((features,xy.to(features.dtype)),-1)).flatten(1)
        semantic=torch.cat((self.action(native),self.word(reads).flatten(2)),-1)
        q=self.query(semantic).reshape(b,8,128)
        att=((q@self.key(sp).transpose(-1,-2))/128**.5).softmax(-1)
        visual_read=(att@sp).reshape(b,2,4*128)
        result=self.read(torch.cat((semantic,local[:,None].expand(-1,2,-1),visual_read),-1)).float()
        return result[:,:,:self.e],result[:,:,self.e:],heat,offs,self.color(features[:,rune]).float(),self.visible(v.amax((-1,-2))).float()
