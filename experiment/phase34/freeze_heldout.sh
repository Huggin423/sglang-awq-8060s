#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
proj=$HOME/sglang-qwen35-27b-20261116
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e RAYON_NUM_THREADS=2 \
  -v "$PWD:/out" -v "$proj/public-cache-20261127/data:/data:ro" -v "$proj/Qwen3.5-27B-AWQ:/model:ro" \
  --entrypoint python3 sha256:a67fb68483f05249ce102a1494fe5f97b3c2c133c8822b715d9d36c0fd172259 /out/phase34/heldout.py
sha256sum heldout_dataset.json > heldout_dataset.sha256
