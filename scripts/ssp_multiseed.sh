#!/usr/bin/env bash
# 100 independent runs for the multi-seed table (Table 6).
set -e
python -m tasks.ssp.train --model mimo_fast --config paper --seeds 100 \
  --seed 42 --epochs 50 --output-dir results
