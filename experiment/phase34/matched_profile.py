"""Capture single-request cold prefills of the same two real lengths in both engines."""
import json
from pathlib import Path
from replay_ids import request,run
import os

rows=json.loads(Path(os.environ['MAIN_MANIFEST']).read_text())['rows']
short=next(r for r in rows if r['input_tokens']==233)
long=max(rows,key=lambda r:r['input_tokens'])
with request('/flush_cache?timeout=60') as f:
    assert b'Cache flushed' in f.read()
with request('/start_profile',dict(output_dir='/traces',activities=['CPU','GPU'],num_steps=4,profile_by_stage=False,
             profile_id='matched',profile_prefix='operator',with_stack=False,record_shapes=False,detailed_annotations=True)) as f:
    assert f.status==200
for row in [short,long]:
    with request('/flush_cache?timeout=60') as f: assert b'Cache flushed' in f.read()
    result=run(dict(row,max_tokens=2),'matched')
    assert result['hit']==0 and result['n']==2
# One subsequent iteration triggers automatic trace export.
with request('/generate',dict(text='done',sampling_params=dict(max_new_tokens=1,temperature=0))) as f:
    assert json.load(f)['meta_info']['completion_tokens']==1
