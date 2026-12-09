#!/usr/bin/env bash
# Paper config, single seed (Table 1 / Table 5).
set -e
python -m tasks.ssp.train --model mimo_fast --config paper --seeds 1 \
  --epochs 50 --output-dir results
