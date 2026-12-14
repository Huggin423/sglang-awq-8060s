"""Recompute every end-to-end statistic from client SSE and native server logs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
ARM_ORDER=['v0','fixedmix','v1_sched','kernel_only','v2_full']


def q(values,p):
    return sorted(values)[math.ceil(len(values)*p)-1] if values else None


def write_csv(path,items):
    if not items: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0])); w.writeheader(); w.writerows(items)


def jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def gaps(row):
    return [t1-t0 for (i,t0),(j,t1) in zip(row['points'],row['points'][1:]) if j==i+1]


def server(log):
    stats=[]
    for m in re.finditer(r'(Prefill|Decode) batch \[(\d+)\][^\n]*?full token usage: ([\d.]+),[^\n]*?mamba usage: ([\d.]+),[^\n]*?#queue-req: (\d+)',log):
        _,_,kv,mamba,wait=m.groups();stats.append((float(kv),float(mamba),int(wait)))
    if not stats:raise ValueError('No native pool samples')
    steps=[(int(i),mode,int(rows),int(decode)) for i,mode,rows,decode in re.findall(r'SYSOPT_ROWS iter=(\d+) mode=(\w+) rows=(\d+) decode=(\d+)',log)]
    mixed=[r for _,_,r,d in steps if d]
    extends=[r for _,_,r,d in steps if not d]
    return dict(kv_peak=max(x[0] for x in stats),mamba_peak=max(x[1] for x in stats),waiting_peak=max(x[2] for x in stats),
                mixed=len(mixed) if steps else None,mixed_peak=max(mixed,default=None),large_prefills=sum(x>256 for x in extends) if steps else None,
                pure_ge512=sum(r>=512 for r in extends) if steps else None,pure_peak=max(extends,default=None),compile_warnings=log.count('to compile after serving started'))


def compute(run_dirs,out):
    out.mkdir(parents=True,exist_ok=True)
    matrix=[];seq=[];strata=[];request_table=[]
    for repeat,runs in enumerate(run_dirs,1):
        for split,manifest in [('main','dataset.json'),('heldout','heldout_dataset.json')]:
            frozen={r['id']:r for r in json.loads((ROOT/manifest).read_text())['rows']}
            baseline_file=runs/'v0/raw'/f'{split}.jsonl'
            if not baseline_file.exists():continue
            if not (runs/'v0/raw'/f'{split}.summary.json').exists():continue
            reference={r['id']:r for r in jsonl(baseline_file)}
            assert set(reference)==set(frozen)
            for arm in ARM_ORDER:
                d=runs/arm/'raw'
                if not (d/f'{split}.summary.json').exists(): continue
                rows=jsonl(d/f'{split}.jsonl')
                assert len(rows)==40 and {r['id'] for r in rows}==set(frozen)
                lat=[];itl=[];worst=[];exact=0;matching=0;total_slots=0
                details=[]
                for r in rows:
                    id_=r['id']; base=reference[id_]['output_ids']; ids=r['output_ids']; cfg=frozen[id_]
                    assert r['input_tokens']==cfg['input_tokens'] and r['cap']==cfg['max_tokens'] and r['n']==len(ids)
                    assert r['points'][0][0]==1 and r['points'][-1][0]==len(ids)
                    same=ids==base;exact+=same
                    pos=sum(a==b for a,b in zip(ids,base));matching+=pos;total_slots+=max(len(base),len(ids))
                    mismatch=next((i for i,(a,b) in enumerate(zip(ids,base),1) if a!=b),None)
                    if mismatch is None and len(base)!=len(ids):mismatch=min(len(base),len(ids))+1
                    delta=r['points'][0][1]-r['send'];ig=gaps(r)
                    lat.append(delta);itl.extend(ig)
                    if ig:worst.append(max(ig))
                    seq.append(dict(round=repeat,split=split,arm=arm,id=id_,corpus=cfg['corpus'],exact=same,matching_positions=pos,
                                    compared_positions=max(len(base),len(ids)),first_divergent_position=mismatch))
                    details.append(dict(round=repeat,split=split,arm=arm,id=id_,corpus=cfg['corpus'],input_tokens=r['input_tokens'],
                             output_tokens=r['n'],ttft=delta,worst_itl=max(ig,default=None),queue=r['timing']['queue_time'],hit=r['hit'],exact=same))
                request_table.extend(details)
                for corpus in ['wild','lmsys']:
                    subset=[r for r in details if r['corpus']==corpus]
                    strata.append(dict(round=repeat,split=split,arm=arm,corpus=corpus,n=len(subset),mean_ttft=mean(r['ttft'] for r in subset),
                                       ttft95=q([r['ttft'] for r in subset],.95),worst_itl95=q([r['worst_itl'] for r in subset if r['worst_itl'] is not None],.95),
                                       exact=sum(r['exact'] for r in subset)))
                wall=max(r['end'] for r in rows)-min(r['send'] for r in rows);tokens=sum(r['n'] for r in rows)
                s=server((d/f'{split}.server.log').read_text())
                if arm in ('v1_sched','v2_full'):
                    assert s['mixed'] and s['mixed_peak']<=256
                matrix.append(dict(round=repeat,split=split,arm=arm,n=len(rows),tokens=tokens,seconds=wall,req_s=len(rows)/wall,tok_s=tokens/wall,
                                   ttft50=q(lat,.5),ttft95=q(lat,.95),itl50=q(itl,.5),itl95=q(itl,.95),itl_max=max(itl),
                                   worst_stream95=q(worst,.95),exact=exact,seq_rate=exact/len(rows),position_rate=matching/total_slots,
                                   observed_gaps=len(itl),expected_gaps=tokens-len(rows),**s))
    for r in matrix:
        b=next(x for x in matrix if (x['round'],x['split'],x['arm'])==(r['round'],r['split'],'v0'))
        for k in ['req_s','tok_s','ttft95','itl95','itl_max']:
            r[k+'_delta']=r[k]-b[k]
            r[k+'_factor']=r[k]/b[k] if k in ('req_s','tok_s') else b[k]/r[k]
    comparisons=[]
    for split in ['main','heldout']:
        pairs=[(0,'v1_sched',0,'v2_full'),(0,'fixedmix',0,'v1_sched')]
        if split=='heldout':
            pairs.extend((0,a,1,a) for a in ['v0','fixedmix','v2_full'])
        for i,a,j,b in pairs:
            paths=[run_dirs[k]/arm/'raw'/f'{split}.jsonl' for k,arm in [(i,a),(j,b)]]
            if not all(f.with_suffix('.summary.json').exists() for f in paths):continue
            left,right=[{r['id']:r['output_ids'] for r in jsonl(f)} for f in paths]
            assert set(left)==set(right)==set(range(40))
            lengths=[max(len(left[k]),len(right[k])) for k in left]
            common=[next((j for j,(u,v) in enumerate(zip(left[k],right[k])) if u!=v),min(len(left[k]),len(right[k]))) for k in left]
            comparisons.append(dict(split=split,left=a,left_round=i+1,right=b,right_round=j+1,
                                    exact=sum(left[k]==right[k] for k in left),n=len(left),
                                    matching_prefix_tokens=sum(common),compared_positions=sum(lengths)))
    write_csv(out/'paired_output_audit.csv',comparisons)
    write_csv(out/'matrix.csv',matrix);write_csv(out/'output_agreement.csv',seq)
    write_csv(out/'requests.csv',request_table);write_csv(out/'corpus.csv',strata)
    (out/'matrix.json').write_text(json.dumps(matrix,indent=2))
    return matrix


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--runs',type=Path,default=ROOT/'phase34_runs')
    ap.add_argument('--repeats',type=Path,default=ROOT/'phase34_repeats')
    ap.add_argument('--out',type=Path,default=ROOT/'phase34_tables')
    a=ap.parse_args();compute([a.runs,a.repeats],a.out)
