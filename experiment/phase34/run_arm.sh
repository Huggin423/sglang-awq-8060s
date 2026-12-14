#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
export ARM=${1:?}
shift
export OVERLAY=${OVERLAY:-$here/overlay} SHARED_CACHE=${SHARED_CACHE:-$root/cache}
runs=${RUNS:-$root/phase34_runs}
dir="$runs/$ARM"
mkdir -p "$dir"
cd "$dir"
if [[ -e raw/ready.json ]]; then echo "Existing arm directory $dir"; exit 1; fi
cp "$here/matched_profile.py" "$here/serve_arm.sh" "$here/replay_ids.py" "$root/record_launch.py" .
bash serve_arm.sh >startup-process.log 2>&1 & server=$!
finish() { touch stop-service; wait "$server" || true; }
trap finish EXIT
for i in $(seq 1 600); do
  if [[ -s raw/ready.json ]]; then break; fi
  if ! kill -0 "$server" 2>/dev/null; then cat startup-process.log; exit 1; fi
  sleep 2
done
test -s raw/ready.json
python3 record_launch.py
python3 - <<'PY'
from replay_ids import request
import json
with request('/generate',dict(text='A short warmup.',sampling_params=dict(temperature=0,max_new_tokens=4))) as r:
    assert json.load(r)['meta_info']['completion_tokens']>0
PY
if [[ "$ARM" == v0 && " $* " == *" main "* && " $* " != *" profile "* ]]; then
  set -- "$@" profile
fi
for tag in "$@"; do
  export MANIFEST="$root/dataset.json"
  if [[ $tag == heldout ]]; then export MANIFEST="$root/heldout_dataset.json"; fi
  sha256sum "$MANIFEST" > "raw/$tag.manifest.sha256"
  if [[ $tag == profile ]]; then
    python3 replay_ids.py 8 "$tag" profile
  else
    python3 replay_ids.py 8 "$tag"
  fi
done

if [[ " $* " == *" main "* && ( "$ARM" == v0 || "$ARM" == v2_full ) ]]; then
  MAIN_MANIFEST="$root/dataset.json" python3 matched_profile.py
fi
