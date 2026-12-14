#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
proj=$HOME/sglang-qwen35-27b-20261116
image=sha256:a67fb68483f05249ce102a1494fe5f97b3c2c133c8822b715d9d36c0fd172259
out=${OVERLAY:-$here/overlay}
mkdir -p "$out" "${SHARED_CACHE:-$here/../cache}"
exec 8>"$proj/benchmark.lock"
flock -n 8
if fuser /dev/kfd >/dev/null 2>&1; then echo "GPU in use"; exit 2; fi
docker run --rm --device /dev/kfd --device /dev/dri --network none --shm-size 8g \
  -v "$proj/Qwen3.5-27B-AWQ:/model:ro" -v "$here/kernel:/experiment:ro" -v "${SHARED_CACHE:-$here/../cache}:/cache" \
  -e XDG_CACHE_HOME=/cache -e TRITON_CACHE_DIR=/cache/triton -e HF_HUB_OFFLINE=1 \
  --entrypoint python3 "$image" /experiment/bench.py > "$out/micro.log" 2> "$out/micro.stderr"
docker run --rm --network none --entrypoint cat "$image" /sgl-workspace/sglang/python/sglang/srt/hardware_backend/gpu/quantization/awq_kernels.py > "$out/native_awq.py"
python3 build_kernel.py "$out/native_awq.py" "$out/micro.log" "$out"
cp kernel/{compact_awq,fused_tile,layout_ops}.py "$out/"
