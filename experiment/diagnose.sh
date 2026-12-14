#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until test -s raw/c8.summary.json; do sleep 5; done
c=$(python3 choose_load.py)
bash capture.sh "$c"
