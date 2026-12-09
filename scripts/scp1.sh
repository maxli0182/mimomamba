#!/usr/bin/env bash
# SCP1 classification, five seeds (Table 7 / Appendix H.1).
set -e
python -m tasks.uea.train --model mimo_memory --scan-backend vectorized \
  --seeds 5 --steps 10000 --output-dir results
