"""Paired device timings on real native/concatenated Qwen3.5 weights, independent of requests."""
from pathlib import Path
import json
import random
import statistics

from safetensors import safe_open
import torch
from sglang.kernels.ops.quantization.awq_triton import awq_dequantize_triton
from compact_awq import split_awq
from fused_tile import fused
from layout_ops import dequant

model=Path('/model')
index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
projections={'down':['mlp.down_proj'],'out':['linear_attn.out_proj'],
             'qkvz':['linear_attn.in_proj_qkv','linear_attn.in_proj_z'],
             'gateup':['mlp.gate_proj','mlp.up_proj']}


def tensors(projection,layer):
    result=[]
    for field in ['qweight','scales','qzeros']:
        pieces=[]
        for proj in projections[projection]:
            name=f'model.language_model.layers.{layer}.{proj}.{field}'
            with safe_open(str(model/index[name]),framework='pt',device='cpu') as f:
                pieces.append(f.get_tensor(name))
        result.append(torch.cat(pieces,dim=1).cuda())
    return result


def run(name,x,q,s,z):
    if name=='native':
        return x @ awq_dequantize_triton(q,s,z)
    if name=='split':
        return split_awq(x,q,s,z)
    if name=='layout':
        return x @ dequant(q,s,z,transpose=True,pad=64,bk=64,bn=64)
    bm,bn,bk,w=map(int,name.split('x'))
    return fused(x,q,s,z,bm,bn,bk,w)


def measure(name,shape,weights,seed,rounds):
    q,s,z=weights
    torch.manual_seed(seed)
    x=torch.randn((shape,q.shape[0]),device=q.device,dtype=s.dtype)
    if shape<=32:
        options=['native','split','16x64x32x4']
    elif shape<=95:
        options=['native','32x64x32x4','128x128x32x8']
    elif shape<=256:
        options=['native','128x128x32x8','64x64x32x4']
    else:
        options=['native','layout']
    reference=run('native',x,q,s,z).float()
    checks={}
    samples={k:[] for k in options}
    for opt in options:
        output=run(opt,x,q,s,z).float()
        err=(reference-output).abs()
        checks[opt]=dict(max_abs=err.max().item(),rel_l2=(err.norm()/reference.norm()).item(),
                         violations=int((~torch.isfinite(output)|(err>0.01+0.01*reference.abs())).sum().item()))
        run(opt,x,q,s,z)
    torch.cuda.synchronize()
    rng=random.Random(seed)
    for _ in range(rounds):
        rng.shuffle(options)
        for opt in options:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record(); result=run(opt,x,q,s,z); b.record(); b.synchronize()
            samples[opt].append(a.elapsed_time(b))
            del result
    return dict(name=name,m=shape,k=q.shape[0],n=q.shape[1]*8,samples_ms=samples,
                median_ms={k:statistics.median(v) for k,v in samples.items()},checks=checks)


if __name__=='__main__':
    for name in projections:
        w=tensors(name,1)
        for m in [1,2,3,4,5,6,7,8,9,16,32,33,64,95,96,128,192,255,256,512,1024,2048,4096]:
            print(json.dumps(measure(name,m,w,17001+m,7)),flush=True)
        del w
