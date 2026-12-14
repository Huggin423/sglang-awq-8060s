"""Select the first tested load within 10% of both observed throughput maxima."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent/'raw'
rows=[json.loads((p/f'c{i}.summary.json').read_text()) for i in [1,2,4,8]]
top_r=max(r['qps'] for r in rows)
top_t=max(r['otps'] for r in rows)
hits=[r for r in rows if r['qps']>=.9*top_r and r['otps']>=.9*top_t]
chosen=hits[0] if hits else rows[-1]
(p/'selection.json').write_text(json.dumps(dict(selected=chosen['concurrency'],within_90_percent_both=[r['concurrency'] for r in hits],max_req_s=top_r,max_output_tok_s=top_t),indent=2))
print(chosen['concurrency'])
