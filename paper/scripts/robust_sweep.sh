#!/usr/bin/env bash
# Robustness sweep (sigma 1, joint): learning rate and width variants, 3 seeds x 3 archs.
# Trains, then extracts per-checkpoint state-space features.
# usage: bash scripts/robust_sweep.sh
cd "$(dirname "$0")/.." || exit 1
PY=../.venv/Scripts/python.exe
for v in lr1e-3 w64 w256 lr1e-4; do
  for arch in gru lstm rnn; do
    for seed in 0 1 2; do
      $PY scripts/train_one.py --config configs/robust/$v.json --arch $arch --objective joint --sigma 1 --seed $seed --out-root results/runs_robust/$v > /dev/null && echo "$(date +%T) trained $v $arch $seed"
    done
  done
  $PY scripts/extract_statespace.py --sigma 1 --objective joint --seeds 0 1 2 --root results/runs_robust/$v && echo "$(date +%T) statespace $v done"
done
