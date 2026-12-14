"""Seeded sample from distinct real sessions. Run in the pinned CPU-only image."""
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

prior=json.loads(Path('/out/dataset.json').read_text())
prior_sessions={r['session_sha256'] for r in prior['rows']}
prior_prompts={r['input_ids_sha256'] for r in prior['rows']}
seed = 261207
rng = random.Random(seed)
tokenizer = AutoTokenizer.from_pretrained('/model', local_files_only=True)
rows, audit = [], {}
for name, folder, field in [('wild',Path('/data'),'conversation_hash'), ('lmsys',Path('/data/lmsys/data'),'conversation_id')]:
    eligible, seen, scanned = [], set(), []
    files = sorted(folder.glob('train-*.parquet'))
    old_files={r['file'] for r in prior['rows'] if r['corpus']==name}
    files=[f for f in files if f.name not in old_files] or files
    for file in rng.sample(files,min(3,len(files))):
        pf = pq.ParquetFile(file)
        for g in rng.sample(range(pf.num_row_groups),min(2,pf.num_row_groups)):
            total = pf.metadata.row_group(g).num_rows
            indexes = set(rng.sample(range(total), min(256,total)))
            scanned.append([file.name,g,len(indexes)])
            offset = 0
            for batch in pf.iter_batches(row_groups=[g], batch_size=32, columns=[field,'conversation']):
                for j in range(batch.num_rows):
                    idx = offset+j
                    if idx not in indexes:
                        continue
                    sid = str(batch.column(0)[j].as_py())
                    if sid in seen or hashlib.sha256(sid.encode()).hexdigest() in prior_sessions:
                        continue
                    seen.add(sid)
                    src = batch.column(1)[j].as_py()
                    seq = [dict(role=m['role'],content=m.get('content') or '') for m in src]
                    positions = [i for i in range(len(seq)-1) if seq[i]['role']=='user' and seq[i+1]['role']=='assistant']
                    rng.shuffle(positions)
                    for i in positions:
                        answer = seq[i+1]['content']
                        if len(answer)>4000 or not answer:
                            continue
                        count = len(tokenizer.encode(answer,add_special_tokens=False))
                        if not 35<=count<=120 or sum(len(m['content']) for m in seq[:i+1])>12000:
                            continue
                        try:
                            prompt = tokenizer.apply_chat_template(seq[:i+1],tokenize=False,add_generation_prompt=True)
                        except Exception as exc:
                            raise ValueError((file.name,g,idx,i)) from exc
                        ids = tokenizer.encode(prompt)
                        if 128<=len(ids)<=1024:
                            eligible.append(dict(corpus=name,file=file.name,row_group=g,row=idx,user_index=i,
                                session_sha256=hashlib.sha256(sid.encode()).hexdigest(),prompt=prompt,input_tokens=len(ids),
                                input_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                                max_tokens=count))
                            break
                offset+=batch.num_rows
    unique={r['input_ids_sha256']:r for r in eligible}
    audit[name]=dict(groups=scanned,eligible=len(unique))
    rows.extend(rng.sample([r for k,r in unique.items() if k not in prior_prompts],20))
rng.shuffle(rows)
assert len({r['input_ids_sha256'] for r in rows})==40
for i,r in enumerate(rows): r['id']=i
assert not prior_sessions.intersection(r['session_sha256'] for r in rows)
assert not prior_prompts.intersection(r['input_ids_sha256'] for r in rows)
with Path('/out/heldout_dataset.json').open('x') as f:
    json.dump(dict(seed=seed,audit=audit,rows=rows),f,ensure_ascii=False)
