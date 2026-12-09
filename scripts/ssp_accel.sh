#!/usr/bin/env bash
# Coefficient-space backend with the optional execution optimizations.
set -e
python -m tasks.ssp.train --model mimo_memory --scan-backend vectorized \
  --cuda-graphs --seeds 1 --epochs 50 --output-dir results
