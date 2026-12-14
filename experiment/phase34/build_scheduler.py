"""Patch the pinned native scheduler. PrefillAdder already deducts decode slots."""
import hashlib
from pathlib import Path
import sys
p,out=map(Path,sys.argv[1:])
assert hashlib.sha256(p.read_bytes()).hexdigest()=='b3746669a3343ceaa726c7cf389537526f33c4fda0429bdee94a68814633aa91'
s=p.read_text()
anchor='        # Prefill policy\n        # Get BLOCK_M'
assert s.count(anchor)==1
s=s.replace(anchor,'''        if self.is_mixed_chunk and running_bs and not running_batch.is_prefill_only:
            # Total budget. PrefillAdder deducts running_bs exactly once.
            chunked_prefill_size = min(chunked_prefill_size, 256)

'''+anchor)
anchor='        batch.forward_iter = self.forward_ct\n'
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'''        if batch.forward_mode.is_extend():
            rows = sum(batch.extend_lens)
            decode = len(batch.decoding_reqs or []) if batch.forward_mode.name == "MIXED" else 0
            if decode and rows > 256:
                raise RuntimeError(f"Mixed budget exceeded: {rows} rows with {decode} decode")
            logger.info("SYSOPT_ROWS iter=%s mode=%s rows=%s decode=%s",
                        self.forward_ct, batch.forward_mode.name, rows, decode)
''')
compile(s,str(out),'exec')
out.write_text(s)
