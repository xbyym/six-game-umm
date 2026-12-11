"""Public Lance MoT with the two-action information-flow mask."""
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from runtime_paths import PROJECT, MODELS
LANCE=PROJECT/"Lance"
sys.path[:0]=[str(LANCE),str(LANCE/"modeling/lance"),str(PROJECT/"src")]
from qwen2_navit import Qwen2MoTDecoderLayer, Qwen2Config, Qwen2RMSNorm
from modeling.vit.qwen2_5_vl_vit import Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLVisionConfig
from modeling_utils import TimestepEmbedder

PUBLIC=MODELS/"Lance_3B_Video"
READ=((0,), (0,1), (0,1,2), (0,1,2,3), (0,1,2,3,4), (0,1,2,3,4,5),
      (6,), (6,7), (0,1,2,3,6,8), (0,1,2,3,4,5,6,7,8,9))

class MaskList(list):
    def to(self,device):
        return self

def attention(lengths,device,disable_event_reads=False,*,disable_rule_reads=False,disable_understanding_rule_reads=False):
    group=torch.repeat_interleave(torch.arange(10,device=device),torch.tensor(lengths,device=device))
    table=torch.tensor([[j in row for j in range(10)] for row in READ],device=device)
    if disable_event_reads:
        table[8:,3]=False
        table[8:,5]=False
    if disable_rule_reads:
        # V1 and V2 cannot directly attend to the full rule span, including color queries.
        table[8:,1]=False
    if disable_understanding_rule_reads:
        # Remove rule keys from A1, E1, A2 and E2; preserve within-rule computation.
        table[2:6,1]=False
    allowed=table[group[:,None],group[None,:]]
    n=len(group)
    # Efficient SDPA needs the pitch aligned, including for an unaligned text length.
    bias=torch.zeros((n,(n+7)//8*8),dtype=torch.bfloat16,device=device)[:,:n]
    # A single event and five trajectory points share attention with hundreds of patches.
    # Preserve the causal edges and increase their prior weight within the native softmax.
    for j,boost in ((3,2.8),(5,2.8),(6,1.4),(7,1.4)):
        bias.add_(((group[:,None]>=8)&(group[None,:]==j))*boost)
    return MaskList([bias.masked_fill_(~allowed,-torch.inf)])

def copy_group(module,name,f):
    with torch.no_grad():
        for k,p in module.named_parameters():
            p.copy_(f.get_tensor(name+"."+k))

def coords_grid(h,t,device,start=0):
    y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(h,device=device),indexing="ij")
    return torch.stack((torch.full_like(y,t),y+start,x+start),-1).reshape(-1,3)

class Joint(nn.Module):
    def __init__(self,restore=False):
        super().__init__()
        self.tokenizer=Tokenizer.from_file(str(PUBLIC/"tokenizer.json"))
        self.token_ids={}
        self.disable_video_event_reads=False
        self.disable_video_rule_reads=False
        self.disable_understanding_rule_reads=False
        self.fixed_action_width=0
        c=Qwen2Config.from_json_file(str(PUBLIC/"llm_config.json"))
        c.qk_norm=c.qk_norm_und=c.qk_norm_gen=True
        c.freeze_und=False
        vc=Qwen2_5_VLVisionConfig.from_pretrained(str(MODELS/"Qwen2.5-VL-ViT"))
        vc._attn_implementation="sdpa"
        self.vision=Qwen2_5_VisionTransformerPretrainedModel(vc)
        self.layers=nn.ModuleList()
        with safe_open(str(PUBLIC/"model.safetensors"),framework="pt") as f:
            if not restore: copy_group(self.vision,"vit_model",f)
            for i in range(c.num_hidden_layers):
                with torch.device("meta"): layer=Qwen2MoTDecoderLayer(c,i)
                layer.to_empty(device="cpu")
                if not restore: copy_group(layer,f"language_model.model.layers.{i}",f)
                self.layers.append(layer)
            self.words=nn.Embedding(c.vocab_size,c.hidden_size)
            self.lm_head=nn.Linear(c.hidden_size,c.vocab_size,bias=False)
            self.unnorm=Qwen2RMSNorm(c.hidden_size,eps=c.rms_norm_eps)
            self.gennorm=Qwen2RMSNorm(c.hidden_size,eps=c.rms_norm_eps)
            self.time_embedder=TimestepEmbedder(c.hidden_size)
            self.vae2llm=nn.Linear(48,c.hidden_size)
            self.llm2vae=nn.Linear(c.hidden_size,48)
            for m,n in [(self.words,"language_model.model.embed_tokens"),(self.lm_head,"language_model.lm_head"),(self.unnorm,"language_model.model.norm"),(self.gennorm,"language_model.model.norm_moe_gen"),(self.time_embedder,"time_embedder"),(self.vae2llm,"vae2llm"),(self.llm2vae,"llm2vae")]:
                if not restore: copy_group(m,n,f)
            pos=f.get_tensor("latent_pos_embed.pos_embed").view(-1,64,64,2048)[:3,:20,:20].float().clone()
            self.register_buffer("pos",pos,persistent=False)
        self.path=nn.Sequential(nn.Linear(5,256),nn.SiLU(),nn.Linear(256,2048))
        self.event=nn.Parameter(self.words.weight[self.tokenizer.encode("事件").ids[-1]].detach().clone())
        self.bits=nn.Linear(2048,4)
        self.register_buffer("codes",torch.tensor([self.tokenizer.encode(chr(65+i)).ids[-1] for i in range(16)]))

    def text(self,s,device):
        if s not in self.token_ids:
            self.token_ids[s]=self.tokenizer.encode(s,add_special_tokens=False).ids
        return self.words(torch.tensor(self.token_ids[s],device=device))

    def vision_tokens(self,image):
        # Qwen image processor layout: time-paired patches, packed in 2x2 merge groups.
        x=F.interpolate(image.permute(2,0,1)[None].float()/255,(336,336),mode="bicubic",align_corners=False,antialias=True)[0]
        x=(x-x.new_tensor([.48145466,.4578275,.40821073])[:,None,None])/x.new_tensor([.26862954,.26130258,.27577711])[:,None,None]
        x=x[:,None].expand(-1,2,-1,-1).reshape(3,2,12,2,14,12,2,14)
        x=x.permute(2,5,3,6,0,1,4,7).reshape(576,-1)
        return self.vision(x,torch.tensor([[1,24,24]],device=x.device))

    def forward(self,image,hold,noise,t,rule,actions,xy,control,branches,spatial_gain=0.0,return_events=False):
        device=hold.device
        visual=self.vision_tokens(image)
        size=hold.shape[1]
        if hold.shape[2]!=size or size>self.pos.shape[1]:
            raise ValueError(("unsupported latent grid",hold.shape))
        pos=self.pos[:,:size,:size]
        anchor=self.vae2llm(hold[0])+pos[0]
        colors=torch.stack([self.text(w,device).mean(0) for w in branches])
        r=torch.cat((self.text(rule,device),colors))
        state=self.text("状态",device)[-1:]
        slots=torch.cat((self.event[None],self.event[None]+colors,self.event[None]+state))
        acts=[torch.cat((control[j:j+1],self.text("动作："+a,device))) for j,a in enumerate(actions)]
        real_action_lengths=[len(a) for a in acts]
        if self.fixed_action_width:
            if max(real_action_lengths)>self.fixed_action_width:
                raise ValueError(("action exceeds fixed width",actions,real_action_lengths))
            acts=[F.pad(a,(0,0,0,self.fixed_action_width-len(a))) for a in acts]
        traj=[]
        for j in (0,1):
            coord=xy[4*j:4*j+5]
            diff=torch.cat((torch.zeros_like(coord[:1]),coord[1:]-coord[:-1]))
            traj.append(self.path(torch.cat((coord,diff,torch.arange(5,device=device)[:,None]/4),1))+control[j])
        v=self.vae2llm(noise)+pos[1:]+self.time_embedder(t.reshape(1))[0]
        if spatial_gain:
            axis=(torch.arange(size,device=device,dtype=torch.float32)+.5)/size
            iy,ix=torch.meshgrid(axis,axis,indexing="ij");grid=torch.stack((ix,iy),-1)
            guides=[]
            for j,features in enumerate(traj):
                points=xy[4*j:4*j+5].float()
                distance=(grid[None]-points[:,None,None]).square().sum(-1)
                heat=torch.exp(-distance/(2*.055**2))
                guides.append(torch.einsum("khw,kd->hwd",heat.to(features.dtype),features)/heat.sum(0).clamp_min(1)[:,:,None])
            v=v+spatial_gain*torch.stack(guides).to(v.dtype)
        groups=[torch.cat((visual,anchor.flatten(0,1))),r,acts[0],slots,acts[1],slots,*traj,v[0].flatten(0,1),v[1].flatten(0,1)]
        lengths=list(map(len,groups))
        obs=torch.cat((coords_grid(12,0,device),coords_grid(size,0,device)))
        textpos=[]
        cursor=max(18,size+2)
        for length,real in zip(lengths[1:6],(len(r),real_action_lengths[0],len(slots),real_action_lengths[1],len(slots))):
            pos=torch.arange(cursor,cursor+real,device=device)
            textpos.append(F.pad(pos,(0,length-real),value=cursor))
            cursor+=real
        textpos=torch.cat(textpos)[:,None].expand(-1,3)
        move=torch.cat([torch.cat((torch.arange(5,device=device)[:,None]+4*j,(xy[4*j:4*j+5].flip(1)*(size-1))),1) for j in (0,1)])
        coords=torch.cat((obs,textpos,move,coords_grid(size,4,device),coords_grid(size,8,device)))
        freq=1e6**(-torch.arange(0,128,2,device=device).float()/128)
        angle=torch.cat([coords[:,i:i+1]*a for i,a in enumerate(freq.split([16,24,24]))],1).repeat(1,2)
        rope=(angle.cos().bfloat16(),angle.sin().bfloat16())
        x=torch.cat(groups).bfloat16()
        bounds=[0]
        for n in lengths: bounds.append(bounds[-1]+n)
        # ViT/text/event tokens use the understanding expert, observed VAE tokens use generation.
        und=torch.cat((torch.arange(len(visual),device=device),torch.arange(bounds[1],bounds[6],device=device)))
        gen=torch.cat((torch.arange(len(visual),bounds[1],device=device),torch.arange(bounds[6],bounds[-1],device=device)))
        mask=attention(lengths,device,self.disable_video_event_reads,
                       disable_rule_reads=self.disable_video_rule_reads,
                       disable_understanding_rule_reads=self.disable_understanding_rule_reads)
        if self.fixed_action_width:
            for group,real in zip((2,4),real_action_lengths):
                mask[0][:,bounds[group]+real:bounds[group+1]]=-torch.inf
        for depth,layer in enumerate(self.layers):
            x=layer(x,[len(x)],mask,rope,und,gen,mode_forward="validation")
            if depth==15:
                # A video patch preferentially reads the color slot that localizes to that
                # part of its observed image. Each action uses its own causal event slots.
                idx=[bounds[3]+1,bounds[3]+2,bounds[5]+1,bounds[5]+2]
                keys=F.normalize(self.unnorm(x[:len(visual)]).float(),dim=-1)
                queries=F.normalize(self.unnorm(x[idx]).float(),dim=-1)
                middle=40*queries@keys.T
                heat=(middle-middle.amax(1,keepdim=True)).exp().reshape(4,1,12,12)
                heat=F.interpolate(heat,(size,size),mode="bilinear",align_corners=False).flatten(1)
                bias=mask[0].clone()
                for action in (0,1):
                    start=bounds[8+action]
                    for j in range(2*action+2):
                        bias[start:start+size*size,idx[j]]+=7*heat[j].to(bias.dtype)
                # Maintain an 8-element aligned row stride for efficient masked attention.
                aligned=F.pad(bias,(0,(-len(x))%8))
                mask=MaskList([aligned[:,:len(x)]])
        ev=self.unnorm(x[[bounds[3],bounds[5]]])
        # Training-only localization readouts share the text embedding and native features.
        door_ev=self.unnorm(x[[bounds[3]+1,bounds[3]+2,bounds[5]+1,bounds[5]+2]])
        state_ev=self.unnorm(x[[bounds[3]+3,bounds[5]+3]])
        door_read=self.bits(door_ev).reshape(2,2,4).float()
        # Two alternative, game-specific reactions and four shared progression/interaction readouts.
        generic=self.bits(ev).float()
        bits=torch.cat((generic[:,:1],door_read[:,:,2:].mean(-1),generic[:,1:]),1)
        result=(self.llm2vae(self.gennorm(x[bounds[8]:])).reshape_as(noise).float(),bits,self.bits(state_ev).float())
        if return_events:
            slot_indices=[bounds[g]+j for g in (3,5) for j in range(4)]
            return (*result,self.unnorm(x[slot_indices]).reshape(2,4,-1))
        return result
