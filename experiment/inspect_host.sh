#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=raw
{ date --iso-8601=seconds; uname -a; lscpu; head -6 /proc/meminfo; docker version --format '{{.Server.Version}}'; mpstat -V; pidstat -V; } > "$out/host.txt"
for file in /sys/class/drm/card*/device/mem_info_*; do
  if [[ -r "$file" ]]; then echo "$file $(cat "$file")"; fi
done > "$out/drm-snapshot.txt"
name=$(cat raw/container-name.txt 2>/dev/null || echo sysopt-v2-native)
docker exec "$name" sh -c 'py-spy --version; python3 -c "import torch,sglang; print(torch.__version__, torch.version.hip, sglang.__version__)"' > "$out/versions.txt"
python3 - <<'PY'
import hashlib,json
from pathlib import Path
m=Path.home()/'sglang-qwen35-27b-20261116/Qwen3.5-27B-AWQ'
idx=json.loads((m/'model.safetensors.index.json').read_text())['weight_map']
cfg=json.loads((m/'config.json').read_text())
p=Path('checkpoint_config.json')
fixed=json.loads(p.read_text()) if p.exists() else cfg
copy=json.loads(json.dumps(fixed))
if fixed!=cfg:
    copy['quantization_config']['modules_to_not_convert'].remove('self_attn.qkv_proj')
assert copy==cfg
d=dict(original_sha256=hashlib.sha256((m/'config.json').read_bytes()).hexdigest(),load_config_sha256=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None,
       original_exclusions=cfg['quantization_config']['modules_to_not_convert'],active_exclusions=fixed['quantization_config']['modules_to_not_convert'],
       attention_kqv_weight_keys=[k for k in idx if 'self_attn' in k and k.endswith(('.q_proj.weight','.k_proj.weight','.v_proj.weight'))])
Path('raw/model-metadata.json').write_text(json.dumps(d,indent=2))
PY
