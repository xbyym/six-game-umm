"""Differentiable chunked delta rule, using a triangular solve for the within-chunk recurrence."""
import torch
from torch.nn import functional as F


def training_delta(query,key,value,g,beta,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=False,**kwargs):
    if kwargs:
        raise ValueError("Unsupported delta options")
    with torch.autocast('cuda',enabled=False):
        q,k,v=[x.transpose(1,2).float() for x in (query,key,value)]
        if use_qk_l2norm_in_kernel:
            q=q*(q.square().sum(-1,keepdim=True)+1e-6).rsqrt()
            k=k*(k.square().sum(-1,keepdim=True)+1e-6).rsqrt()
        q=q*(k.shape[-1]**-.5)
        batch,heads,length,dk=k.shape
        dv=v.shape[-1]; chunk=32;pad=(-length)%chunk
        q,k,v=[F.pad(x,(0,0,0,pad)).reshape(batch,heads,-1,chunk,x.shape[-1]) for x in (q,k,v)]
        decay=F.pad(g.transpose(1,2).float(),(0,pad)).reshape(batch,heads,-1,chunk).cumsum(-1)
        scale=F.pad(beta.transpose(1,2).float(),(0,pad)).reshape(batch,heads,-1,chunk,1)
        mask=(decay.unsqueeze(-1)-decay.unsqueeze(-2)).tril().exp().tril()
        kb=k*scale
        eye=torch.eye(chunk,device=q.device,dtype=q.dtype)
        lower=((kb@k.transpose(-2,-1))*mask).tril(-1)+eye
        targets=torch.cat((v*scale,kb*decay.exp().unsqueeze(-1)),dim=-1)
        encoded=torch.linalg.solve_triangular(lower,targets,upper=False,unitriangular=True)
        u,w=encoded.split((dv,dk),dim=-1)
        attn=((q@k.transpose(-1,-2))*mask).tril()
        state=q.new_zeros(batch,heads,dk,dv) if initial_state is None else initial_state.float();chunks=[]
        for i in range(q.shape[2]):
            d=decay[:,:,i];update=u[:,:,i]-w[:,:,i]@state
            chunks.append((q[:,:,i]*d.exp().unsqueeze(-1))@state+attn[:,:,i]@update)
            weighted=k[:,:,i]*(d[...,-1:]-d).exp().unsqueeze(-1)
            state=state*d[...,-1,None,None].exp()+weighted.transpose(-1,-2)@update
        out=torch.cat(chunks,dim=2)[:,:,:length].transpose(1,2).contiguous().to(query.dtype)
        return out,state if output_final_state else None
