import torch, math
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
N=224
depth=32
def rotary(n,device):
    a=torch.arange(12,device=device);y,x=torch.meshgrid(a,a,indexing='ij')
    pos=torch.cat([torch.stack((torch.zeros_like(x),y,x),-1).reshape(144,3),torch.arange(18,18+n-144,device=device)[:,None].expand(-1,3)]).float()
    f=1e6**(-torch.arange(0,128,2,device=device).float()/128)
    angle=torch.cat([pos[:,j:j+1]*s for j,s in enumerate(f.split([16,24,24]))],1).repeat(1,2)
    return angle.cos().bfloat16(),angle.sin().bfloat16()

def attention_mask(group):
    allow=(group[:,:,None]>=group[:,None,:]) & (group[:,None,:]!=7)
    return torch.zeros(allow.shape,device=group.device,dtype=torch.bfloat16).masked_fill_(~allow,-torch.inf)[:,None]

def layer_forward(layer,h,mask,cs,sn,kv_sink=None):
    # Exactly the understanding path. Groups 0..5 cannot read any generation tokens.
    norm=layer.input_layernorm(h)
    B,L,D=h.shape
    att=layer.self_attn
    def project(p,n): return p(norm).view(B,L,n,128).transpose(1,2)
    def rot(t):
        a,b=t.chunk(2,-1)
        return t*cs+torch.cat((-b,a),dim=-1)*sn
    q=rot(att.q_norm(project(att.q_proj,16)))
    k=rot(att.k_norm(project(att.k_proj,2)))
    v=project(att.v_proj,2)
    if kv_sink is not None:kv_sink(k,v)
    with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
        z=F.scaled_dot_product_attention(q,k.repeat_interleave(8,1),v.repeat_interleave(8,1),attn_mask=mask)
    h=h+att.o_proj(z.transpose(1,2).reshape(B,L,D))
    return h+layer.mlp(layer.post_attention_layernorm(h))
