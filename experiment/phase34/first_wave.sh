#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for arm in v1_sched v0 fixedmix; do
 date -Is
 bash run_arm.sh "$arm" main heldout
done
touch first_wave.complete
