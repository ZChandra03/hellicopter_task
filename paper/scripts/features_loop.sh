#!/usr/bin/env bash
# Keep extracting features for a sigma until all its runs (n_expected) have features.csv.
# usage: bash scripts/features_loop.sh <sigma> <n_expected> <worker_tag>
cd "$(dirname "$0")/.." || exit 1
S=$1; N=$2; TAG=$3
for i in $(seq 1 200); do
  ../.venv/Scripts/python.exe scripts/extract_features.py --sigma "$S"
  n=$(ls results/runs/sigma_${S}/*/*/seed_*/features.csv 2>/dev/null | wc -l)
  echo "$(date +%T) [$TAG] features done: $n/$N"
  [ "$n" -ge "$N" ] && break
  sleep 60
done
