#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python test_core.py
for seed in 1007 1008 1009; do
  for arm in a b c; do
    python train.py --arm "$arm" --seed "$seed" "$@"
  done
done
python summarize.py
