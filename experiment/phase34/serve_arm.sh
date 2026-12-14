#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
arm=${ARM:?}
overlay=${OVERLAY:?}
shared_cache=${SHARED_CACHE:?}
proj=$HOME/sglang-qwen35-27b-20261116
image=sha256:a67fb68483f05249ce102a1494fe5f97b3c2c133c8822b715d9d36c0fd172259
name=sysopt-v2-native
if docker container inspect "$name" >/dev/null 2>&1; then name="sysopt-v2-native-$(date +%s)-$$"; fi
port=31286
mkdir -p raw traces "$shared_cache"
test ! -e raw/ready.json
exec 8>"$proj/benchmark.lock"
flock -n 8 || { echo 'AMD benchmark lock occupied'; exit 2; }
if fuser /dev/kfd >/dev/null 2>&1; then echo 'GPU in use'; exit 2; fi
test -z "$(ss -ltnH sport = :31286)"
umask 077
printf "%s\n" "$name" > raw/container-name.txt
python3 -c 'import secrets;print(secrets.token_hex(24))' > .admin
docker image inspect "$image" --format '{{.Id}} {{json .RepoDigests}}' > raw/image.txt
start() {
  local mode=$1
  local extra=() extra_mixed=()
  if [[ $mode == compat ]]; then
    extra+=(-v "$root/checkpoint_config.json:/model/config.json:ro")
  fi
  local chunk=8192
  case "$arm" in
    v0|kernel_only) ;;
    fixedmix) chunk=256; extra_mixed=(--enable-mixed-chunk);;
    v1_sched|v2_full) extra_mixed=(--enable-mixed-chunk)
      extra+=(-v "$overlay/scheduler.py:/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py:ro");;
    *) return 2;;
  esac
  if [[ $arm == v2_full || $arm == kernel_only ]]; then
    local sg=/sgl-workspace/sglang/python/sglang
    extra+=(-v "$overlay/awq_kernels.py:$sg/srt/hardware_backend/gpu/quantization/awq_kernels.py:ro")
    for unit in fused_tile layout_ops compact_awq; do
      extra+=(-v "$overlay/$unit.py:$sg/kernels/ops/quantization/$unit.py:ro")
    done
  fi
  docker run -d --name "$name" --network host --device /dev/kfd --device /dev/dri --cap-add SYS_PTRACE \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" --shm-size 8g \
    -e HF_HUB_OFFLINE=1 -e SGLANG_USE_AITER=0 -e SGLANG_MAMBA_CONV_DTYPE=float16 -e SGLANG_LOG_FORWARD_ITERS=1 \
    -e XDG_CACHE_HOME=/cache -e TRITON_CACHE_DIR=/cache/triton \
    -v "$proj/Qwen3.5-27B-AWQ:/model:ro" -v "$root/traces:/traces" -v "$shared_cache:/cache" \
    "${extra[@]}" "$image" python3 -m sglang.launch_server --model-path /model --served-model-name Qwen3.5-27B-AWQ \
    --host 127.0.0.1 --port "$port" --quantization awq --dtype half --tp-size 1 --attention-backend triton --sampling-backend pytorch \
    --context-length 8192 --max-total-tokens 4096 --max-mamba-cache-size 55 --max-running-requests 8 --mem-fraction-static 0.65 \
    --schedule-policy fcfs --chunked-prefill-size "$chunk" "${extra_mixed[@]}" --enable-metrics --decode-log-interval 1 --admin-api-key "$(cat .admin)" > "raw/container-$mode.id"
}
wait_ready() {
  for i in $(seq 1 600); do
    if curl -fsS --max-time 2 http://127.0.0.1:31286/health >/dev/null 2>&1; then
      python3 - <<'PYSTATE'
import json,urllib.request
from pathlib import Path
key=Path('.admin').read_text().strip()
req=urllib.request.Request('http://127.0.0.1:31286/server_info',headers={'Authorization':'Bearer '+key})
with urllib.request.urlopen(req) as res:
    state=json.loads(res.read().decode().replace(key,'<redacted>'))
import os
assert state['enable_mixed_chunk'] == (os.environ['ARM'] in ('fixedmix','v1_sched','v2_full'))
Path('raw/ready.tmp').write_text(json.dumps(state))
Path('raw/ready.tmp').replace('raw/ready.json')
PYSTATE
      return
    fi
    [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == true ]] || return 1
    sleep 2
  done
  return 1
}
save_log() {
  docker logs -t "$name" 2>&1 | python3 -c 'from pathlib import Path;import sys;sys.stdout.write(sys.stdin.read().replace(Path(".admin").read_text().strip(),"<redacted>"))' > "$1"
}
# The distributed checkpoint stores floating-point Q/K/V, which SGLang names
# collectively self_attn.qkv_proj. Verify metadata before native-model startup.
python3 - <<'PYCFG'
import json
from pathlib import Path
root=Path.home()/'sglang-qwen35-27b-20261116/Qwen3.5-27B-AWQ'
cfg=json.loads((root/'config.json').read_text())
weight_map=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
assert any(k.endswith('self_attn.q_proj.weight') for k in weight_map)
assert not any(k.endswith('self_attn.q_proj.qweight') for k in weight_map)
exclusions=cfg['quantization_config']['modules_to_not_convert']
if 'self_attn.qkv_proj' not in exclusions:
    exclusions.append('self_attn.qkv_proj')
Path('checkpoint_config.json').write_text(json.dumps(cfg,indent=2))
PYCFG
start compat
wait_ready || { save_log raw/compat-start.log; exit 4; }
docker inspect --format '{{json .Mounts}}' "$name" > raw/mounts.json
save_log raw/startup.log
echo ready
while [[ ! -f stop-service ]]; do
  [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == true ]] || break
  sleep 3
done
save_log raw/server.log
docker stop "$name" >/dev/null
