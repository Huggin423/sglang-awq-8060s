"""Freeze a dispatch table using paired microbenchmarks only (no serving measurements)."""
import hashlib
import json
import math
from pathlib import Path
import sys

raw,bench,out=map(Path,sys.argv[1:])
assert hashlib.sha256(raw.read_bytes()).hexdigest()=='281b7d7282dcbebe22f208454c6bd2dea20b346b8bc01133fccc7bd30ef4609f'
rows=[json.loads(l) for l in bench.read_text().splitlines() if l.startswith('{"name":')]
data={(r['name'],r['m']):r for r in rows}
buckets=[(1,8,list(range(1,9))),(9,32,[9,16,32]),(33,95,[33,64,95]),(96,256,[96,128,192,255,256]),(512,4096,[512,1024,2048,4096])]
routes={}
records=[]
for name in ['down','out','gateup','qkvz']:
    for low,high,sizes in buckets:
        group=[data[name,m] for m in sizes]
        eligible=[option for option in group[0]['median_ms'] if all(r['checks'][option]['violations']==0 for r in group)]
        speeds={k:math.exp(sum(math.log(r['median_ms']['native']/r['median_ms'][k]) for r in group)/len(group)) for k in eligible}
        winner=max(speeds,key=speeds.get)
        shape=(group[0]['k'],group[0]['n'])
        routes.setdefault(shape,[]).append((low,high,winner))
        records.append(dict(name=name,k=shape[0],n=shape[1],low=low,high=high,methods=speeds,chosen=winner))
(out/'dispatch.json').write_text(json.dumps(records,indent=2))
s=raw.read_text(); anchor='class AWQLinearKernel:'
s=s.replace(anchor,'_SYSOPT_ROUTES = '+repr(routes)+'\n\n\n'+anchor)
anchor='        out = awq_dequantize(qweight, scales, qzeros)\n        out = torch.matmul(reshaped_x, out)'
assert s.count(anchor)==1
s=s.replace(anchor,'''        from sglang.kernels.ops.quantization.layout_ops import dequant, is_target_gpu, log_first_use
        from sglang.kernels.ops.quantization.compact_awq import split_awq
        from sglang.kernels.ops.quantization.fused_tile import fused

        rows, k = reshaped_x.shape
        n = qweight.shape[1] * 8
        method = "native"
        if (is_hip() and is_target_gpu(reshaped_x.device) and self.quant_config.group_size == 128
                and reshaped_x.dtype == scales.dtype == torch.float16 and reshaped_x.is_contiguous()
                and qweight.is_contiguous() and scales.is_contiguous() and qzeros.is_contiguous()):
            for low, high, candidate in _SYSOPT_ROUTES.get((k, n), ()):
                if low <= rows <= high:
                    method = candidate
                    break
        if method == "native":
            out = torch.matmul(reshaped_x, awq_dequantize(qweight, scales, qzeros))
        else:
            log_first_use(method, k, n, rows)
            if method == "layout":
                out = torch.matmul(reshaped_x, dequant(qweight, scales, qzeros, transpose=True, pad=64, bk=64, bn=64))
            elif method == "split":
                out = split_awq(reshaped_x, qweight, scales, qzeros)
            else:
                bm, bn, bk, warps = map(int, method.split("x"))
                out = fused(reshaped_x, qweight, scales, qzeros, bm, bn, bk, warps)''')
compile(s,'awq_kernels.py','exec')
(out/'awq_kernels.py').write_text(s)
