"""Measure whether native joint updates retain the verified understanding task on validation layouts."""
import argparse
import gc
import sys
from pathlib import Path
import torch
from torch import nn

from native_features import Lance,WORK,PROJECT,MODELS,IMAGES,phrases,store
from train_understanding import OUTDIR,readrows,vocab,Grounded,Data,evaluate,jsonout

class Restored(Lance):
    def __init__(self,folder):
        import model_games as mg
        from tokenizers import Tokenizer
        io=torch.load(folder/'io-vision-readouts.pt',mmap=True,map_location='cpu',weights_only=True)
        cfg=mg.Qwen2Config.from_json_file(str(mg.PUBLIC/'llm_config.json'))
        cfg.qk_norm=cfg.qk_norm_und=cfg.qk_norm_gen=True;cfg.freeze_und=False
        self.tok=Tokenizer.from_file(str(mg.PUBLIC/'tokenizer.json'))
        vc=mg.Qwen2_5_VLVisionConfig.from_pretrained(str(MODELS/'Qwen2.5-VL-ViT'))
        vc._attn_implementation='flash_attention_2'
        self.vision=mg.Qwen2_5_VisionTransformerPretrainedModel(vc).to(device='cuda:0',dtype=torch.bfloat16).eval()
        self.vision.load_state_dict({k.removeprefix('base.vision.'):v for k,v in io.items() if k.startswith('base.vision.')})
        self.words=nn.Embedding.from_pretrained(io['base.words.weight'].to(device='cuda:0',dtype=torch.bfloat16))
        self.event=io['base.event'].to(device='cuda:0',dtype=torch.bfloat16)
        self.layers=[]
        for i in range(cfg.num_hidden_layers):
            with torch.device('meta'):layer=mg.Qwen2MoTDecoderLayer(cfg,i)
            st=torch.load(folder/f'layer-{i:02d}.pt',mmap=True,map_location='cpu',weights_only=True)
            dev='cuda:0' if i<12 else 'cuda:1'
            for name,p in list(layer.named_parameters()):
                if 'moe_gen' not in name:
                    head,_,key=name.rpartition('.')
                    setattr(layer.get_submodule(head),key,nn.Parameter(st[name].to(device=dev,dtype=torch.bfloat16),requires_grad=False))
            self.layers.append(layer.eval())
        self.last=self.layers[-1];self.outscale=io['base.unnorm.weight']
        self.readout={k.removeprefix('aux.'):v for k,v in io.items() if k.startswith('aux.')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('step',type=int);ap.add_argument('--branch',default='joint');args=ap.parse_args()
    torch.set_num_threads(3);d=OUTDIR/args.branch;folder=d/'checkpoints'/f'step-{args.step:06d}';assert (folder/'ready.json').is_file()
    variant=args.branch+'-audit-'+str(args.step);cache=WORK/variant/'val';cache.mkdir(parents=True,exist_ok=True)
    net=Restored(folder);labels=vocab(readrows('train'));rows=readrows('val')
    grouped={}
    for r in rows:
        x=r['input'];grouped.setdefault(x['image'],{})[(x['rule'],*phrases(x))]=x
    with torch.inference_mode():
        allnames=sorted(grouped)
        for start in range(0,len(allnames),24):
            fn=cache/f'{start:05d}.pt'
            if fn.exists():continue
            names=allnames[start:start+24]
            vv=torch.cat([net.images([IMAGES/n for n in names[j:j+4]]) for j in range(0,len(names),4)])
            cases=[(i,key,x) for i,name in enumerate(names) for key,x in grouped[name].items()];slots=[]
            for j in range(0,len(cases),4):
                subset=cases[j:j+4]
                slots.append(net.slots([x for i,k,x in subset],vv[[i for i,k,x in subset]]).cpu())
            store(dict(images=names,visual=vv.cpu(),keys=[(names[i],*k) for i,k,x in cases],slots=torch.cat(slots)),fn)
        tail={k:({n:s.cpu() for n,s in v.items()} if isinstance(v,dict) else v.cpu()) for k,v in net.tail().items()}
        readout={n:v.clone() for n,v in net.readout.items()}
    del net,vv;gc.collect();torch.cuda.empty_cache()
    with torch.cuda.device(1):
        net=Grounded(tail,*map(len,labels)).cuda()
        net.load_state_dict(readout,strict=False)
        threshold=(__import__('json').loads((OUTDIR/'lance/test.json').read_text()))['threshold']
        result=evaluate(net,Data(variant,'val',labels),labels,threshold,True);result.pop('predictions')
        result.update(step=args.step,split='val')
        jsonout(result,d/f'val-{args.step:06d}'/'understanding.json')
        print(result['metrics'],flush=True)
if __name__=='__main__':main()
