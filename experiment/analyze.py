"""Offline accounting on the unmodified SGLang host logs, client events, OS samples and Kineto traces."""
import csv
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import re
from statistics import mean

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
OUT=ROOT/'tables'
OUT.mkdir(exist_ok=True)

def read(path):
    return json.loads(path.read_text())

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False))

def csvout(name,rows):
    if not rows: return
    with (OUT/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def q(v,p):
    return sorted(v)[math.ceil(len(v)*p)-1] if v else None

def union(intervals):
    result=[]
    for a,b in sorted(intervals):
        if b<=a: continue
        if result and a<=result[-1][1]:
            result[-1][1]=max(result[-1][1],b)
        else:
            result.append([a,b])
    return result

def length(intervals):
    return sum(b-a for a,b in union(intervals))

def clip(intervals,a,b):
    return [(max(a,x),min(b,y)) for x,y in intervals if min(b,y)>max(a,x)]

def fetch_rows(name):
    return [json.loads(l) for l in (RAW/f'{name}.jsonl').read_text().splitlines()]

def curve():
    entries=[]
    for tag in ['c1','c2','c4','c8','diag']:
        summary_path=RAW/f'{tag}.summary.json'
        if not summary_path.exists(): continue
        d=read(summary_path)
        records=fetch_rows(tag)
        assert sorted(r['id'] for r in records)==list(range(40))
        stats=[]
        for line in (RAW/f'{tag}.server.log').read_text().splitlines():
            m=re.search(r'(Prefill|Decode) batch \[(\d+)\]',line)
            if not m: continue
            def field(k):
                match=re.search(re.escape(k)+r': ([\d.]+)',line)
                return float(match[1]) if match else None
            stats.append(dict(mode=m[1],iteration=int(m[2]),kv=field('full token usage'),mamba=field('mamba usage'),
                kv_count=field('#full token'),mamba_count=field('mamba num'),running=field('#running-req'),waiting=field('#queue-req')))
        assert stats and len({s['iteration'] for s in stats})==len(stats)
        csvout(tag+'-batches.csv',stats)
        compiles=[l for l in (RAW/f'{tag}.server.log').read_text().splitlines() if 'took' in l and 'to compile after serving started' in l]
        d.update(kv_peak=max(s['kv'] for s in stats),mamba_peak=max(s['mamba'] for s in stats),
                 prefill_steps=sum(s['mode']=='Prefill' for s in stats),decode_steps=sum(s['mode']=='Decode' for s in stats),
                 compiled_slow_kernel_warnings=len(compiles),traced_first=min(s['iteration'] for s in stats),traced_last=max(s['iteration'] for s in stats),
                 max_waiting=max(s['waiting'] for s in stats),output_stops=dict(Counter(r['finish']['type'] for r in records)))
        entries.append(d)
    write('curve.json',entries)
    return entries

def application():
    rows=fetch_rows('diag')
    reference=fetch_rows('c1')
    normal=[b-a for r in reference for (i,a),(j,b) in zip(r['points'],r['points'][1:]) if j==i+1]
    threshold=q(normal,.95)
    pf={r['rid']:(r['timing']['forward_entry_time'],r['timing']['prefill_finished_time']) for r in rows}
    per_request=[]
    gaps=[]
    for r in rows:
        start=r['send']
        ttft=r['points'][0][1]-start
        a,b=pf[r['rid']]
        queue=r['timing']['queue_time']
        others=union(v for k,v in pf.items() if k!=r['rid'])
        own=[]
        for (i,t),(j,u) in zip(r['points'],r['points'][1:]):
            if j!=i+1: continue
            gap=u-t
            overlap=length(clip(others,t,u))
            # 20 ms excludes sub-millisecond delivery/clock boundary noise.
            record=dict(rid=r['rid'],token_from=i,token_to=j,seconds=gap,other_prefill_seconds=overlap,
                        exceeds_reference_p95=gap>threshold,associated=overlap>=.020 and gap>threshold)
            own.append(record)
            gaps.append(record)
        worst=max(own,key=lambda g:g['seconds']) if own else None
        per_request.append(dict(rid=r['rid'],ttft=ttft,queue=queue,prefill_wall=b-a,other_ttft=ttft-queue-(b-a),
                                cached=r['hit'],observed=len(own),worst=worst['seconds'] if worst else None,
                                worst_associated=worst['associated'] if worst else False))
    csvout('diag-itl.csv',gaps)
    csvout('diag-requests.csv',per_request)
    associated=[g['seconds'] for g in gaps if g['associated']]
    exposed=[g['seconds'] for g in gaps if g['other_prefill_seconds']>=.020]
    unexposed=[g['seconds'] for g in gaps if g['other_prefill_seconds']<.020]
    totals={k:sum(r[k] for r in per_request) for k in ['ttft','queue','prefill_wall','other_ttft']}
    out=dict(total=totals,mean={k:v/len(rows) for k,v in totals.items()},threshold=threshold,observed=len(gaps),
             affected=sum(r['worst_associated'] for r in per_request),worst_stream_count=sum(r['worst'] is not None for r in per_request),
             worst_stream_p50=q([r['worst'] for r in per_request if r['worst'] is not None],.5),
             worst_stream_p95=q([r['worst'] for r in per_request if r['worst'] is not None],.95),
             durations={k:dict(n=len(v),p50=q(v,.5),p95=q(v,.95),maximum=max(v,default=None))
                        for k,v in [('associated',associated),('exposed',exposed),('unexposed',unexposed)]})
    write('application.json',out)

def cpu():
    cp=RAW/'cpu'
    mp=[]
    header=None
    for line in (cp/'mpstat.txt').read_text().splitlines():
        parts=line.split()
        if 'CPU' in parts and '%usr' in parts:
            header=parts[parts.index('CPU'):]
        elif header and parts and parts[0]!='Average:' and len(parts)>=len(header):
            vals=parts[-len(header):]
            if vals[0]=='all' or vals[0].isdigit():
                try: mp.append(dict(zip(header,[vals[0],*map(float,vals[1:])])))
                except ValueError: pass
    cpu_all=[r for r in mp if r['CPU']=='all']
    avg={k:mean(r[k] for r in cpu_all) for k in ['%usr','%sys','%iowait','%idle']}
    per_core=defaultdict(list)
    for r in mp:
        if r['CPU']!='all':per_core[r['CPU']].append(100-r['%idle'])
    samples=defaultdict(list)
    gpu={}
    with (cp/'samples.csv').open() as f:
        for r in csv.DictReader(f):
            samples[(r['pid'],r['comm'])].append(r)
            gpu[r['time']]=float(r['gpu_busy_percent'])
    processes=[]
    hz=float((cp/'clk_tck').read_text())
    for (pid,comm),vals in samples.items():
        if len(vals)<2:continue
        a,b=vals[0],vals[-1]
        secs=float(b['time'])-float(a['time'])
        def diff(k):return float(b[k])-float(a[k])
        processes.append(dict(pid=pid,comm=comm,seconds=secs,usr_pct=100*diff('utime_ticks')/hz/secs,sys_pct=100*diff('stime_ticks')/hz/secs,
                              vol_ctx_s=diff('voluntary_ctx')/secs,invol_ctx_s=diff('involuntary_ctx')/secs,
                              threads_first=a['threads'],threads_last=b['threads']))
    csvout('cpu-processes.csv',processes)
    stacks={}
    details=[]
    for path in sorted((ROOT/'traces').glob('*.stacks')):
        cnt=Counter()
        total=0
        for line in path.read_text().splitlines():
            s,sep,n=line.rpartition(' ')
            if not sep or not n.isdigit():continue
            total+=int(n)
            leaf=s.split(';')[-1]
            cnt[leaf]+=int(n)
        stacks[path.name]=dict(samples=total,top=cnt.most_common(10))
        details.extend(dict(source=path.name,leaf=k,samples=n) for k,n in cnt.most_common())
    csvout('cpu-python-leaves.csv',details)
    write('cpu.json',dict(host=avg,samples=len(cpu_all),busiest_mean_core=max((mean(v),k) for k,v in per_core.items()),
                          gpu_busy=dict(count=len(gpu),mean=mean(gpu.values()),p50=q(list(gpu.values()),.5),p95=q(list(gpu.values()),.95)),
                          processes=processes,pyspy=stacks))

def classify(name,cat):
    n=name.lower()
    if cat not in ('kernel','gpu_kernel') or 'memcpy' in n or 'memset' in n: return '内存拷贝或清零'
    if re.search(r'gemm(?!a)',n) or any(x in n for x in ['awq','cijk','matmul','gemv','rocblas','hipblas','_wmma','_mfma']):return 'AWQ 解量化 / GEMM'
    if any(x in n for x in ['gated_delta','gdn','delta_rule','causal_conv','causalconv','chunk_fwd','fused_recurrent','mamba','ssm','chunk_local','solve_tril','wy_repr','recompute_w_u','qkvzba_split']):return 'Mamba / SSM'
    if n=='_fwd_kernel' or any(x in n for x in ['_fwd_grouped_kernel_stage','_fwd_kernel_stage2','store_kvcache','attn','attention','flash_fwd','flash_decode','paged_kv','rotary','rope','extend_attention']):return 'Attention / 位置编码'
    if any(x in n for x in ['elementwise','pointwise','triton_poi','argmax','sampling','topk','top_k','softmax','silu','rmsnorm','rms_norm','layer_norm','reduce','index','copy_kernel','cat_','vectorized','gather','scatter','l2norm','sigmoid_mul']): return 'Sampling / Elementwise / 归一化'
    return '未归类 kernel'

def gpu():
    results={}
    all_names=[]
    for path in sorted((ROOT/'traces').rglob('*.trace.json.gz')):
        with gzip.open(path,'rt') as f: trace=json.load(f)
        events=trace['traceEvents']
        device=[e for e in events if e.get('ph')=='X' and e.get('cat','').lower() in ('kernel','gpu_kernel','gpu_memcpy','gpu_memset') and e.get('dur',0)>0]
        if not device:continue
        names=Counter();counts=Counter();event_kind={}
        categories=Counter({k:0 for k in ['AWQ 解量化 / GEMM','Attention / 位置编码','Mamba / SSM','Sampling / Elementwise / 归一化','内存拷贝或清零','未归类 kernel']})
        for e in device:
            k=e['name'];cat=e['cat'].lower()
            event_kind[k]=cat
            names[k]+=e['dur'];counts[k]+=1;categories[classify(k,cat)]+=e['dur']
        envelope=min(e['ts'] for e in device),max(e['ts']+e['dur'] for e in device)
        active=union((e['ts'],e['ts']+e['dur']) for e in device)
        busy=sum(b-a for a,b in active)
        sync=[e for e in events if e.get('ph')=='X' and e.get('dur',0)>0 and
              re.search(r'(?:hip|cuda)(?:Device|Stream|Event)Synchronize',e.get('name',''),re.I)]
        waits=union(clip([(e['ts'],e['ts']+e['dur']) for e in sync],*envelope))
        sync_visible=sum(b-a for a,b in waits)
        overlap=0.
        i=j=0
        while i<len(active) and j<len(waits):
            a,b=active[i]
            c,d=waits[j]
            overlap+=max(0,min(b,d)-max(a,c))
            if b<d:i+=1
            else:j+=1
        span=envelope[1]-envelope[0]
        total=sum(names.values())
        labels=[e['name'] for e in events if e.get('cat')=='gpu_user_annotation' and 'step[' in e['name']]
        top=[]
        for n,d in names.most_common():
            row=dict(trace=path.name,event_type=event_kind[n],kernel=n,n=counts[n],total_ms=d/1000,share_pct=100*d/total)
            all_names.append(row)
            if event_kind[n] in ('kernel','gpu_kernel') and len(top)<10:top.append(row)
        results[path.name]=dict(device_events=len(device),span_ms=span/1000,busy_ms=busy/1000,idle_ms=(span-busy)/1000,
                                 idle_pct=100*(span-busy)/span,summed_ms=total/1000,labels=labels,sync_calls=len(sync),sync_ms=sync_visible/1000,sync_gpu_busy_ms=overlap/1000,
                                 categories={k:100*v/total for k,v in categories.most_common()},top=top)
    csvout('gpu-kernels.csv',all_names)
    write('gpu.json',results)

if __name__=='__main__':
    curve()
    if (RAW/'diag.summary.json').exists():
        application()
        if (RAW/'cpu/samples.csv').exists():cpu()
        gpu()
