#!/usr/bin/env bash
# Rerun the complete benchmark on the pinned AMD host.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
image=sha256:a67fb68483f05249ce102a1494fe5f97b3c2c133c8822b715d9d36c0fd172259
mode=${1:-}
render() {
  local dest=$1
  local script=${2:-phase34/publish.py}
  if "${PYTHON:-python3}" -c 'import matplotlib' >/dev/null 2>&1; then
    MPLBACKEND=Agg "${PYTHON:-python3}" -B "$dest/$script"
  elif [[ -x "$base/../plotenv/bin/python" ]]; then
    MPLBACKEND=Agg "$base/../plotenv/bin/python" -B "$dest/$script"
  else
    docker run --rm --network none -u "$(id -u):$(id -g)" -e HOME=/tmp -e MPLBACKEND=Agg -v "$dest:/case" --entrypoint python3 "$image" -B "/case/$script"
  fi
}
if [[ "$mode" != --all ]]; then
  echo "Usage: bash run.sh --all (see environment.md)" >&2
  exit 2
fi
cd "$base"
sha256sum -c ../measurements/manifests.sha256
sha256sum -c dataset.sha256 heldout_dataset.sha256
mkdir -p reproductions
dest=$(mktemp -d "$base/reproductions/run.XXXXXX")
mkdir -p "$dest/phase34/kernel" "$dest/phase34/overlay"
cp "$base"/*.py "$base"/*.sh "$base"/*.md "$base"/{dataset,heldout_dataset}.json "$base"/{dataset,heldout_dataset}.sha256 "$dest/"
cp phase34/*.py phase34/*.sh "$dest/phase34/"
cp phase34/kernel/*.py "$dest/phase34/kernel/"
cd "$dest"
echo "Experiment directory: $dest"
{
  mkdir -p raw
  bash serve.sh > launch.log 2>&1 & pid=$!
  cleanup() { touch stop-service; wait "$pid" || true; }
  trap cleanup EXIT
  for i in $(seq 1 600); do [[ -s raw/ready.json ]] && break; kill -0 "$pid"; sleep 2; done
  test -s raw/ready.json
  bash inspect_host.sh
  python3 record_launch.py
  bash curve.sh
  bash diagnose.sh
  cleanup
  trap - EXIT
  python3 -B analyze.py
  render "$dest" plot.py
  python3 -B report.py
}
sg=/sgl-workspace/sglang/python/sglang
docker run --rm --network none --entrypoint cat "$image" "$sg/srt/managers/scheduler.py" > phase34/overlay/native_scheduler.py
python3 phase34/build_scheduler.py phase34/overlay/native_scheduler.py phase34/overlay/scheduler.py
bash phase34/first_wave.sh >phase34/first_wave.log 2>&1
bash phase34/second_wave.sh >phase34/second_wave.log 2>&1
render "$dest"
echo "Final report: $dest/final_report.md"
