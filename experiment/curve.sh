#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until test -s raw/ready.json && test -s dataset.sha256; do sleep 3; done
sha256sum -c dataset.sha256
python3 - <<'PY'
from replay import request
import json
with request('/generate',dict(text='A short warmup.',sampling_params=dict(temperature=0,max_new_tokens=4))) as res:
    assert json.load(res)['meta_info']['completion_tokens']>0
PY
for c in 1 2 4 8; do
  python3 replay.py "$c" "c$c"
done
