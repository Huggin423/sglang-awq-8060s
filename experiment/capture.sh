#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag=diag
name=$(cat raw/container-name.txt 2>/dev/null || echo sysopt-v2-native)
c=${1:?selected concurrency}
mkdir -p raw/cpu
export LC_ALL=C S_TIME_FORMAT=ISO
getconf CLK_TCK > raw/cpu/clk_tck
docker top "$name" -eo pid,comm > raw/cpu/host-processes.txt
docker exec "$name" ps -eo pid,comm > raw/cpu/container-processes.txt
pids=$(awk 'NR>1 {print $1}' raw/cpu/host-processes.txt | paste -sd, -)
mpstat -P ALL 1 >raw/cpu/mpstat.txt & cpu=$!
pidstat -u -w -p "$pids" 1 >raw/cpu/pidstat.txt & pid=$!
python3 resources.py >raw/cpu/resources.log 2>&1 & monitor=$!
traps() { kill -TERM "$pid" "$cpu" "$monitor" 2>/dev/null || true; }
trap traps EXIT
for entry in scheduler detokenizer tokenizer; do
  case "$entry" in
    scheduler) pat='sglang::schedul';;
    detokenizer) pat='sglang::detoken';;
    tokenizer) pat='^python3$';;
  esac
  p=$(awk -v pat="$pat" '$2 ~ pat {print $1;exit}' raw/cpu/container-processes.txt)
  if [[ -n "$p" ]]; then
    (
      docker exec "$name" py-spy record --nonblocking --threads --rate 19 --duration 75 --format raw --pid "$p" -o "/traces/$entry.active.stacks"
      docker exec "$name" py-spy record --nonblocking --threads --idle --rate 13 --duration 30 --format raw --pid "$p" -o "/traces/$entry.with_idle.stacks"
    ) >"raw/cpu/$entry.spy.log" 2>&1 &
  fi
done
python3 replay.py "$c" "$tag" profile
traps
trap - EXIT
wait || true
