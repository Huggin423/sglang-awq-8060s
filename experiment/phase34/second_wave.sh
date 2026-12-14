#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(dirname "$PWD")
bash micro.sh
bash run_arm.sh v2_full main heldout profile
bash run_arm.sh kernel_only main
export RUNS=${REPEATS:-$root/phase34_repeats}
for arm in v2_full fixedmix v0; do
  bash run_arm.sh "$arm" heldout
done
