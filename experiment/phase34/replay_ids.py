"""Closed-loop replay on loopback. All clocks are taken on the serving host."""
import concurrent.futures
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request

os.chdir(Path(__file__).resolve().parent)
url='http://127.0.0.1:31286'
key=Path('.admin').read_text().strip()
lock=threading.Lock()
name_file=Path('raw/container-name.txt')
container=name_file.read_text().strip() if name_file.exists() else 'sysopt-v2-native'

def request(path, body=None, timeout=300):
    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
    data=None if body is None else json.dumps(body).encode()
    return urllib.request.urlopen(urllib.request.Request(url+path,data=data,headers=headers),timeout=timeout)

def run(row, tag):
    rid=f'{tag}-{row["id"]}'
    body=dict(rid=rid,text=row['prompt'],sampling_params=dict(temperature=0,max_new_tokens=row['max_tokens']),
              stream=True,return_perf_metrics=True)
    points=[]
    output_ids=[]
    t=time.time()
    with request('/generate',body,timeout=1200) as res:
        for msg in res:
            if not msg.startswith(b'data:') or msg[5:].strip()==b'[DONE]':
                continue
            now=time.time()
            f=json.loads(msg[5:])
            if 'error' in f: raise RuntimeError(str(f['error'])[:100])
            meta=f['meta_info']
            n=meta.get('completion_tokens',0)
            if n and (not points or n>points[-1][0]):
                points.append((n,now))
                ids=f['output_ids']
                if len(ids)==n:
                    output_ids=ids
                elif len(ids)==n-len(output_ids):
                    output_ids.extend(ids)
                else:
                    raise ValueError((rid,'incomplete token IDs',n,len(ids)))
    finish=time.time()
    assert points and 0<points[-1][0]<=row['max_tokens'] and meta['prompt_tokens']==row['input_tokens'],(rid,points[-1:] if points else [],meta.get('prompt_tokens'),row['input_tokens'])
    assert meta['finish_reason']['type'] in ('length','stop'),(rid,meta['finish_reason'])
    assert len(output_ids)==points[-1][0]
    result=dict(output_ids=output_ids,rid=rid,id=row['id'],input_tokens=row['input_tokens'],cap=row['max_tokens'],
                send=t,end=finish,points=points,n=points[-1][0],finish=meta['finish_reason'],
                hit=meta.get('cached_tokens'),timing={k:v for k,v in meta.items() if 'time' in k or 'latency' in k})
    with lock:
        with Path('raw',tag+'.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
    return result

def mark(path, value):
    Path(path).write_text(json.dumps(value,indent=2))

def replay(c,tag,profile=False):
    if Path('raw',tag+'.jsonl').exists(): raise FileExistsError(tag)
    with request('/flush_cache?timeout=60') as f: assert b'Cache flushed' in f.read()
    if profile:
        with request('/start_profile', dict(output_dir='/traces',activities=['CPU','GPU'],num_steps=24,profile_by_stage=False,
                    profile_id=tag,profile_prefix='capture',detailed_annotations=True,with_stack=False,record_shapes=False)) as f:
            print('profile',f.read(),flush=True)
    begin=time.time()
    rows=json.loads(Path(os.environ.get('MANIFEST','dataset.json')).read_text())['rows']
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        rec=list(pool.map(lambda r:run(r,tag),rows))
    finish=time.time()
    time.sleep(1)
    def stamp(ts): return dt.datetime.fromtimestamp(ts,dt.timezone.utc).isoformat()
    with Path('raw',tag+'.server.log').open('w') as out:
        res=subprocess.run(['docker','logs','--timestamps','--since',stamp(begin),'--until',stamp(time.time()),container],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
        out.write(res.stdout.decode(errors='replace').replace(key,'<redacted>'))
    start=min(r['send'] for r in rec)
    end=max(r['end'] for r in rec)
    elapsed=end-start
    tt=[r['points'][0][1]-r['send'] for r in rec]
    gaps=[b-a for r in rec for (i,a),(j,b) in zip(r['points'],r['points'][1:]) if j==i+1]
    def q(v,p): return sorted(v)[math.ceil(p*len(v))-1]
    result=dict(tag=tag,concurrency=c,requests=len(rec),tokens=sum(r['n'] for r in rec),seconds=elapsed,qps=len(rec)/elapsed,
                otps=sum(r['n'] for r in rec)/elapsed,ttft=[q(tt,.5),q(tt,.95)],itl=[q(gaps,.5),q(gaps,.95),max(gaps)],
                observed_gaps=len(gaps),expected_gaps=sum(r['n']-1 for r in rec),begin=begin,finish=finish)
    mark(Path('raw',tag+'.summary.json'),result)
    print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    replay(int(sys.argv[1]),sys.argv[2],len(sys.argv)>3 and sys.argv[3]=='profile')
