"""Account device work inside Kineto GPU step annotations, by real mode and actual shape."""
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from metrics import ROOT, write_csv


def profile(path,arm,source):
    with gzip.open(path,'rt') as f: events=json.load(f)['traceEvents']
    steps={}
    for e in events:
        if e.get('cat')!='gpu_user_annotation' or not e['name'].startswith('step['):continue
        label=e['name'];i=re.search(r'forward_id=(\d+)',label)
        key=int(i[1]) if i else label
        if key not in steps or steps[key]['dur']<e['dur']:steps[key]=e
    out=[];operators=[]
    for id_,s in steps.items():
        tag=s['name']; mode=re.search(r'step\[(\w+)',tag)[1];bs=int(re.search(r'bs=(\d+)',tag)[1])
        # Detailed Kineto labels split query rows into context (c) and generation (g).
        context=re.search(r'\bc_sq=(\d+)',tag)
        generation=re.search(r'\bg_sq=(\d+)',tag)
        toks=re.search(r'\btoks=(\d+)',tag)
        if context or generation:
            m=sum(int(match[1]) for match in (context,generation) if match)
        elif toks:
            m=int(toks[1])
        elif mode=='DECODE':
            m=bs
        else:
            raise ValueError(f'Unknown forward row count: {tag}')
        a=s['ts'];b=a+s['dur']
        ev=[e for e in events if e.get('ph')=='X' and e.get('cat') in ('kernel','gpu_kernel','gpu_memcpy','gpu_memset')
            and e['ts']>=a-.01 and e['ts']+e.get('dur',0)<=b+.01]
        if not ev:continue
        dev=Counter();cats=Counter()
        for e in ev:
            n=e['name'];d=e['dur']/1000;dev[n]+=d
            if n=='awq_dequantize_kernel':cat='standalone_awq'
            elif n=='_unpack':cat='layout_unpack'
            elif n in ('_awq_merge','_awq_partial','_gemm'):cat='new_projection'
            elif n.startswith('Cijk') or re.search(r'gemm(?!a)|hipblas|rocblas|matmul|gemv',n,re.I):cat='library_matrix'
            else:cat='other'
            cats[cat]+=d
        total=sum(dev.values());proj=sum(cats[k] for k in ['standalone_awq','layout_unpack','new_projection','library_matrix'])
        rec=dict(arm=arm,source=source,trace=path.name,forward_id=id_,mode=mode,bs=bs,rows=m,label=tag,
                 step_ms=s['dur']/1000,device_ms=total,standalone_ms=cats['standalone_awq'],standalone_pct=100*cats['standalone_awq']/total,
                 layout_unpack_ms=cats['layout_unpack'],all_unpack_ms=cats['standalone_awq']+cats['layout_unpack'],projection_ms=proj,projection_pct=100*proj/total,new_projection_ms=cats['new_projection'],library_matrix_ms=cats['library_matrix'])
        out.append(rec)
        operators.extend(dict(arm=arm,source=source,mode=mode,forward_id=id_,kernel=k,ms=v) for k,v in dev.most_common())
    return out,operators


def run(runs,out):
    paths=[(p,'v0','baseline_archive') for p in sorted((ROOT/'traces').glob('*.trace.json.gz'))]
    for arm in ['v0','v2_full']:
        paths += [(p,arm,'matched' if 'matched' in p.name else 'pressure') for p in sorted((runs/arm/'traces').glob('*.trace.json.gz'))]
    all_steps=[];kernels=[]
    for p,arm,source in paths:
        s,k=profile(p,arm,source);all_steps+=s;kernels+=k
    groups=defaultdict(list)
    for s in all_steps:
        groups[s['arm'],s['source'],s['mode'],s['bs'],s['rows']].append(s)
    agg=[]
    for (arm,source,mode,bs,rows),ss in sorted(groups.items()):
        def avg(k):return sum(x[k] for x in ss)/len(ss)
        agg.append(dict(arm=arm,source=source,mode=mode,bs=bs,rows=rows,steps=len(ss),step_ms=avg('step_ms'),
                        standalone_ms=avg('standalone_ms'),layout_unpack_ms=avg('layout_unpack_ms'),all_unpack_ms=avg('all_unpack_ms'),projection_ms=avg('projection_ms'),device_ms=avg('device_ms'),
                        standalone_pct=100*avg('standalone_ms')/avg('device_ms'),projection_pct=100*avg('projection_ms')/avg('device_ms')))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'profile_steps.csv',all_steps);write_csv(out/'profile_kernels.csv',kernels);write_csv(out/'profile_groups.csv',agg)
    return agg

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--runs',type=Path,default=ROOT/'phase34_runs');a.add_argument('--out',type=Path,default=ROOT/'phase34_tables')
    args=a.parse_args();run(args.runs,args.out)
