#!/usr/bin/env bash
# Run extract_statespace.py over objectives in priority order, repeating until all runs done.
# usage: bash scripts/statespace_loop.sh <sigma> <n_expected>
cd "$(dirname "$0")/.." || exit 1
S=$1; N=$2
for i in $(seq 1 300); do
  for O in joint report lastev_joint hazard; do
    ../.venv/Scripts/python.exe scripts/extract_statespace.py --sigma "$S" --objective $O
  done
  n=$(ls results/runs/sigma_${S}/*/*/seed_*/statespace.csv 2>/dev/null | wc -l)
  echo "$(date +%T) statespace done: $n/$N"
  [ "$n" -ge "$N" ] && break
  sleep 60
done
