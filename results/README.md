# Paper result tables

Numbers quoted from the camera-ready PDF. Each table lists the script
associated with it, and scripts write machine-readable JSON to this directory.
For Table 8 the script runs the in-repo baseline implementations, whose
configurations may differ from the paper's (Mamba-3 here is the SISO,
real-valued variant).

Reproduction status: a single-seed SSP run in this repository is close to the
paper (0.6918 vs 0.688; see the root README); a five-seed SCP1 re-run with the
accelerated path gives a mean of 85.4%. The remaining tables are the paper's
numbers and are not re-run in this repository.

## Table 1 / Table 5 — SSP prediction (50 epochs)

| Model | Params | RMSE mean ↓ | RMSE max ↓ | R² ↑ |
|---|---:|---:|---:|---:|
| LSTM | 50,497 | 0.999 | 2.993 | 0.434 |
| Transformer | 100,801 | 0.748 | 1.926 | 0.467 |
| MIMOMamba | 35,593 | 0.688 | 1.662 | 0.481 |

```bash
python -m tasks.ssp.train --model mimo_fast --seeds 1
python -m tasks.ssp.train --model lstm --seeds 1
python -m tasks.ssp.train --model transformer --seeds 1
```

## Table 6 — SSP multi-seed (N = 100)

| Model | RMSE mean ↓ | R² ↑ | Val loss ↓ |
|---|---:|---:|---:|
| LSTM | 0.974 ± 0.019 | 0.419 ± 0.012 | 0.553 ± 0.019 |
| Transformer | 0.742 ± 0.012 | 0.466 ± 0.009 | 0.509 ± 0.017 |
| MIMOMamba | 0.691 ± 0.013 | 0.467 ± 0.011 | 0.508 ± 0.019 |

```bash
bash scripts/ssp_multiseed.sh
```

## Table 7 — SCP1 classification (5 seeds)

| Model | Accuracy (%) |
|---|---:|
| S5 | 89.9 ± 4.6 |
| LinOSS-IM | 87.8 ± 2.6 |
| LinOSS-IMEX | 87.5 ± 4.0 |
| **MIMOMamba** | **85.5 ± 2.9** |
| Log-NCDE | 83.1 ± 2.8 |
| S6 | 82.8 ± 2.7 |
| LRU | 82.6 ± 3.4 |
| Mamba | 80.9 ± 2.5 |
| NRDE | 80.9 ± 2.5 |
| NCDE | 79.8 ± 5.6 |

```bash
bash scripts/scp1.sh
```

Five-seed SCP1 re-run with the accelerated coefficient scan
(`--scan-backend vectorized`, CUDA Graphs off): mean 85.4%, versus 85.5 ±
2.9% in the paper. The two paths differ only in floating-point reduction
order.

## Table 8 — Extended SSP baselines

| Model | RMSE mean ↓ | RMSE max ↓ | R² ↑ |
|---|---:|---:|---:|
| MIMOMamba | 0.687 | 1.592 | 0.480 |
| Gated DeltaNet | 0.699 | 1.633 | 0.431 |
| Mamba-3 | 0.715 | 1.765 | 0.475 |
| Mamba-2 | 0.717 | 1.746 | 0.459 |
| Transformer | 0.749 | 1.966 | 0.465 |
| PD-SSM | 0.774 | 1.909 | 0.454 |
| LSTM | 0.974 | 2.888 | 0.438 |

```bash
for m in mamba2 mamba3 gated_deltanet pdssm; do
  python -m tasks.ssp.train --model "$m" --seeds 1
done
```

## Table 9 — Polynomial degree ablation (SSP)

| Degree | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RMSE ↓ | 0.6935 | 0.6951 | 0.6746 | 0.6843 | 0.6811 | 0.6839 | 0.6805 |

```bash
bash scripts/ssp_ablation.sh
```

## Tables 10–11 — Memory / throughput (RTX 6000, FP32, batch 8)

Qualitative summary at `d_model = 64`:

* MIMOMamba-Memory inference memory grows linearly with sequence length,
  whereas an explicitly materialized attention matrix grows quadratically
  (the profiler's Transformer baseline uses PyTorch SDPA, whose memory
  profile differs).
* MIMOMamba-Fast training memory grows more slowly with `d_model` than
  Mamba-2.
* MIMOMamba-Fast is faster than pure-PyTorch Mamba-2 in training throughput
  for the sequence lengths used in the paper; the gap depends on shape and
  hardware.

```bash
bash scripts/bench.sh
```

## Provenance notes

* Table 9 was produced with `share_A=True`, dropout 0.3 (`--config paper_shareA`);
  Table 1 used per-head bases and dropout 0.4 (`--config paper`).
* Appendix H.2 notes that the extended baselines use a later multi-head
  configuration, so its MIMOMamba row (0.687) differs slightly from
  Table 1 (0.688).
* Table 6's Val loss column is from the paper; the JSON written by
  `tasks/ssp/train.py` records validation RMSE and R², which is what
  checkpoint selection uses in this repository.
* The Mamba-3 row of Table 8 is the paper's number; the baseline in this
  repository is the SISO, real-valued variant (MIMO and complex states are
  not implemented).
* Checkpoints are selected on a held-out 10% slice of the training segment;
  the test segment is untouched.
