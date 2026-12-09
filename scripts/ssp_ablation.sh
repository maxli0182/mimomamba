#!/usr/bin/env bash
# Polynomial-degree ablation on SSP (Table 9).
# The reported ablation runs used the share_A=True, dropout 0.3 configuration.
set -e
for p in 2 3 4 5 6 7 8; do
  echo "=== degree ${p} ==="
  python -m tasks.ssp.train --model mimo_fast --config paper_shareA \
    --poly-degree "${p}" --seeds 1 --epochs 50 --output-dir results
done
