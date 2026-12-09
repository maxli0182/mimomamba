#!/usr/bin/env bash
# Tables 10-11: memory and throughput on one GPU.
set -e
python -m bench.throughput_memory --device cuda \
  --models mimo_fast,mimo_memory,mamba2,transformer \
  --output results/throughput_memory.json
