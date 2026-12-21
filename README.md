# MIMOMamba

Official code for **MIMOMamba: From Scalar Duality to Matrix-Valued Attention**
(ICML 2026, PMLR 306). [Paper](https://openreview.net/pdf?id=UmQ07sj13y)

**Release note.** This repository is the accelerated release. The experiments
in the paper used the same model without the optional execution optimizations
described below. The two versions are algebraically equivalent but not
floating-point identical, because the accelerated scan changes the reduction
order. The non-accelerated paths (the defaults) are the more portable option:
the acceleration has only been validated on Linux. On Windows, CUDA Graph
capture on sm_120 (RTX 50) devices has been observed to cause system-level
instability, so graph mode stays opt-in (see *Platform support and
stability*). The method and all reported numbers are unchanged.

MIMOMamba generalizes state-space duality to the multi-input multi-output
(MIMO) setting. Each head owns one structured low-rank base matrix
`A_base = diag(d) + U V^T` (rank 4), and every time-varying transition is a
polynomial in that base,

```
A_t = sum_{k=0..p} alpha_{t,k} A_base^k,   same for B_t, C_t
```

so transitions commute by construction while staying dense (cross-channel
coupling inside the recurrence). The recurrence is:

```
h_t = (I + dt_t * A_t / max(||A_t||_F, 1)) h_{t-1} + dt_t * B_t u_t
y_t = C_t h_t,        h_t clamped to [-10, 10]
```

## What is in this release

* One base parameterization (structured low-rank, rank 4) and two
  algebraically equivalent execution backends.
* The two tasks from the paper: internal-wave SSP forecasting and UEA SCP1
  classification, with the paper configurations and baselines.
* A memory/throughput profiler following the paper's RTX 6000 protocol.
* Equivalence, cache and parameter-count tests.

| Task | Data | Config | Paper result |
|---|---|---|---|
| SSP forecasting | synthetic internal-wave sound-speed profiles (80 depths, 300 samples, 10-step history) | 2 layers, `d_model=32`, 4 heads, `p=4`, rank 4 | 35,593 params, RMSE 0.688, R² 0.481 |
| SCP1 classification | UEA `SelfRegulationSCP1` (896 steps, 6 channels, 2 classes) | 2 layers, `d_model=64`, 4 heads, `p=4`, rank 4 | 85.5 ± 2.9 % over 5 seeds |

Traffic forecasting, alternative bases (diagonal, skew-only, Mamba-style
scalar-identity variants), exploratory sweeps and the larger-scale pretraining
infrastructure are intentionally not part of this repository.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`torch>=2.1` is the only hard requirement for the model. `sktime` is only
needed to download SCP1; `pytest` only for the tests. On distributions where
`python` is not on `PATH`, use `python3`; the virtual environment provides both
names once it is activated.

Run the tests with:

```bash
python -m pytest -q
```

Two CUDA-specific tests are skipped when no GPU is available.

## Quickstart

```python
import torch
from mimomamba import MIMOMamba, MIMOConfig

# "parallel" = paper's throughput-oriented implementation
model = MIMOMamba(MIMOConfig(d_model=64, n_layers=2, n_heads=4, d_state=64,
                             poly_degree=4, backend="parallel"))
x = torch.randn(2, 128, 64)
print(model(x).shape, model.count_parameters())

# "coeff" = paper's memory-optimized implementation, same weights/math
model_mem = MIMOMamba(MIMOConfig(d_model=64, n_layers=2, n_heads=4, d_state=64,
                                 poly_degree=4, backend="coeff"))
model_mem.load_state_dict(model.state_dict())
assert torch.allclose(model(x), model_mem(x), atol=1e-4)
```

## The two execution backends

* `backend="parallel"` (paper: **MIMOMamba-Fast**) materializes `A_t, B_t, C_t`
  for the whole sequence and loops over time. It is the faster of the two for
  short sequences when VRAM is available.
* `backend="coeff"` (paper: **MIMOMamba-Memory**) evaluates the same recurrence
  in the polynomial coefficient space. Because `A_t` stays in the polynomial
  ring, its Frobenius norm follows from the Gram matrix of the base powers
  (`||A_t||_F^2 = alpha^T G alpha`), so no `D x D` time-varying matrix is ever
  materialized. Peak inference memory grows linearly with sequence length
  (paper Table 10), whereas an explicitly materialized attention matrix grows
  quadratically; memory-efficient attention kernels (PyTorch SDPA, used by
  the profiler's Transformer baseline) change that memory profile.

Both paths implement the same update, including the Frobenius normalization of
`A_t` and the `[-10, 10]` state clamp. The tests check forward and gradient
agreement: relative error below 1e-10 in float64 for the tested configurations
(not a guarantee for every shape or platform).

## Acceleration (optional)

Two pure-PyTorch execution optimizations are included on top of the same base
and the same recurrence. They are off by default and were not used for the
paper's results.

| Switch | Default | What it does | Scope |
|---|---|---|---|
| `backend` | `"parallel"` | selects Fast or Memory execution | model construction |
| `scan_backend` | `"torch"` | `"vectorized"` batches the `B_t u` and `C_t h` terms over the sequence | `backend="coeff"` only |
| `--cuda-graphs` | off | captures the coefficient scan for one `(batch, seq_len)` shape | training only, CUDA, `L <= graph_max_len` |
| `--graph-max-len` | `512` | skips graph capture for longer sequences | graph only |
| `chunk` (code constant) | `128` | sequence chunk used by the batched terms | memory knob, no math change |

**`scan_backend="vectorized"`.** Only the `A_t h` term depends on the recurrent
state, so `B_t u` and the `C_t h` readout are computed for the whole sequence in
chunks. The recurrence itself is unchanged; only the floating-point reduction
order differs (float64 relative error < 1e-10, float32 < 1e-5, gradients
likewise).

**`--cuda-graphs`.** Captures the entire coefficient-space scan for one fixed
training shape and replays it, removing per-kernel launch overhead. Projections,
the base-matrix stabilization, dropout and the optimizer stay eager. Any other
shape, evaluation and stateful (cached) calls fall back to the eager path; the
graph is never used during inference. The replay is checked against the eager
forward and backward in the tests.

```bash
# vectorized scan only
python -m tasks.ssp.train --model mimo_memory --scan-backend vectorized

# vectorized scan + CUDA Graphs (fixed training shape)
python -m tasks.ssp.train --model mimo_memory --scan-backend vectorized --cuda-graphs

# profile both accelerated variants next to the paper baselines
python -m bench.throughput_memory \
  --models mimo_fast,mimo_memory,mimo_memory_vectorized,mimo_memory_graph,mamba2,transformer
```

`--scan-backend` and `--cuda-graphs` only affect `--model mimo_memory`; other
models ignore them. The graph is captured for the first training shape and only
replayed while `L <= --graph-max-len`.

### Platform support and stability

The acceleration paths were validated on Linux only. Windows is supported on a
best-effort basis; when portability matters, use the non-accelerated defaults,
which have no CUDA Graph dependency. The upstream Mamba CUDA kernels have their
own platform and toolchain constraints; this repository uses only vanilla
PyTorch, so those specific issues do not apply, but environment-specific
problems cannot be excluded.

CUDA Graph capture is sensitive to the platform and driver stack. In our
testing, graph capture on Windows with sm_120 (RTX 50) devices has triggered
system-level crashes (stop errors) instead of Python exceptions; we have not
observed this on Linux. The stop error is a generic Windows failure with many
possible triggers, so the exact cause has not been isolated. Graph mode
therefore stays opt-in and Linux-first.

Related third-party reports, for context rather than as a diagnosis of this
repository:

* [ggml-org/llama.cpp#9727](https://github.com/ggml-org/llama.cpp/issues/9727)
  — CUDA graphs crash on A100 (sm_80); graph instability is not sm_120-only.
* [vllm-project/vllm#70803](https://github.com/vllm-project/vllm/issues/70803)
  — a vLLM/FlashInfer-specific regression: startup hangs inside breakable
  CUDA graph capture on L4 (SM89), a different failure mode.
* [vllm-project/vllm#37242](https://github.com/vllm-project/vllm/issues/37242)
  — community report: CUDA graph capture on RTX 5090 + WSL2 previously caused
  hard crashes attributed to the dxgkrnl/Hyper-V layer, and works again on
  WSL2 2.7.0.
* [microsoft/WSL#40732](https://github.com/microsoft/WSL/issues/40732)
  — a CUDA allocation failure escalates to a Hyper-V VM kernel panic and a
  Windows host stop error.
* [jesdga95/basalt#1815](https://github.com/jesdga95/basalt/issues/1815)
  — native Windows: the same class of stop error with VBS/HVCI enabled
  (VRAM overcommit, not CUDA Graphs).
* [microsoft/WSL#12475](https://github.com/microsoft/WSL/issues/12475)
  — the same class of stop error during WSL installation, with no CUDA
  involved.

### Single-machine measurements

Single-machine numbers on Windows (RTX 5080 Laptop GPU, PyTorch 2.8, FP32,
forward + backward, median of 20 steps), not the paper's profiling results.

| Shape | coefficient ref | vectorized | + CUDA Graph |
|---|---:|---:|---:|
| SSP: B=128, L=10, d=32 | 48.8 ms | 39.7 ms (1.23×) | 13.1 ms (3.72×) |
| B=8, L=256, d=64 | 1190 ms | 677 ms (1.76×) | 54.5 ms (21.9×) |
| B=8, L=1024, d=64 | 4388 ms | 3085 ms (1.42×) | 200 ms (21.9×) |

On the same machine, the paper's SSP setting (50 epochs, batch 128) takes 188 s
with the parallel backend and 130 s with vectorized + graph (1.45×), with
identical test metrics (RMSE 0.6918, max 1.6085, R² 0.4790). The gap to the
scan-level numbers is evaluation, data and head compute, which stay eager.

## Reproduce

SSP (Table 1 / Table 5):

```bash
python -m tasks.ssp.train --model mimo_fast --seeds 1 --output-dir results
```

The first run generates the synthetic SSP dataset at
`./data/simulated_ssp_data_t300.npz`; `--regenerate-data` rebuilds that file
with the same default seed.

100-seed robustness (Table 6; about 5 GPU-hours in total on one GPU; the seeds
can be split across GPUs and run in parallel):

```bash
python -m tasks.ssp.train --model mimo_fast --seeds 100 --output-dir results
```

Polynomial-degree ablation (Table 9):

```bash
bash scripts/ssp_ablation.sh
```

SCP1 (Table 7):

```bash
python -m tasks.uea.train --model mimo_memory --scan-backend vectorized --seeds 5 --steps 10000
```

The parallel backend (`mimo_fast`) is not practical at this sequence length:
with `d_state=64` it needs more than 48 GB at batch 64 and is far slower per
step. The coefficient backend implements the same recurrence (forward and
gradient agreement is covered by the equivalence tests), so it is the
recommended path for SCP1 on a single GPU. If you do run `mimo_fast`, lower
`--batch-size` to fit memory; the effective batch changes, so results are not
directly comparable to Table 7.

The dataset is downloaded by `sktime`, which tries Hugging Face
(`sktime/tsc-datasets`) first and `timeseriesclassification.com` second. The
Hugging Face route needs `pip install huggingface-hub`; where the direct host
is blocked, point the client at a mirror:

```bash
pip install huggingface-hub
HF_ENDPOINT=https://hf-mirror.com python -m tasks.uea.train --model mimo_memory --scan-backend vectorized --seeds 5 --steps 10000
```

If both routes are unavailable, build the cache from the two raw `.ts` files:

```bash
python scripts/prepare_scp1.py
```

It downloads `SelfRegulationSCP1_TRAIN.ts` and `SelfRegulationSCP1_TEST.ts`
when they are missing (Hugging Face, honoring `HF_ENDPOINT`) and writes
`data/uea/SelfRegulationSCP1.npz` with `X` of shape `(N, 896, 6)` and `y` of
shape `(N,)`; the loader picks the cache up automatically.

Memory / throughput profile (Tables 10–11):

```bash
python -m bench.throughput_memory --device cuda
```

Training scripts write a JSON with the exact config, seed, parameter count,
metrics and history next to the printed summary; the benchmark script writes
its table as JSON; `scripts/prepare_scp1.py` writes the dataset cache
(`.npz`).

**Reproduction status.** The tables in this README are the paper's numbers. A
single-seed SSP run in this repository is close:
RMSE 0.6918, max 1.6085, R² 0.4790 (paper: 0.688 / 1.662 / 0.481). A five-seed
SCP1 run with the accelerated coefficient scan (`--scan-backend vectorized`,
CUDA Graphs off) gives a mean of 85.4%, consistent with the paper's 85.5 ±
2.9%; the two paths differ only in floating-point reduction order. The
remaining tables are the paper's numbers and are not re-run here.

## Implementation notes

* Both backends are plain PyTorch; no custom CUDA or Triton kernels are used,
  and the Mamba-2 baseline is implemented the same way, so the comparison is
  like-for-like.
* The Frobenius normalization of `A_t` and the `[-10, 10]` state clamp are part
  of the model used for all results here.
* The accelerated paths do not change either of them.

## Reproducibility notes

* The paper's Table 1 and the Table 9 ablation were produced by different runs:
  Table 9 uses the `share_A=True`, dropout 0.3 configuration
  (`--config paper_shareA`), while Table 1 uses the per-head base and dropout
  0.4 (`--config paper`, default). Both configurations are included.
* Checkpoints are selected on a held-out 10% slice of the training segment;
  the test segment is untouched.
* SCP1 follows the Rusch & Rus (2025) / LinOSS protocol (merged train+test,
  stratified 70/15/15, per-channel normalization, step-based training).
* Wall-clock numbers depend on hardware. The original profiling used a single
  NVIDIA RTX 6000; `bench/throughput_memory.py` reproduces the protocol, not
  the absolute values.

## Citation

```bibtex
@inproceedings{li2026mimomamba,
  title     = {MIMOMamba: From Scalar Duality to Matrix-Valued Attention},
  author    = {Li, Yanbo and Suwandi, Richard Cornelius and Yin, Feng and Sun, Yiyong and Huang, Wei and Pu, Wenqiang},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {PMLR},
  volume    = {306},
  year      = {2026},
  url       = {https://openreview.net/pdf?id=UmQ07sj13y}
}
```

## License

[MITNC-1.0](LICENSE) (MIT + NO CLAUDE License, SPDX `LicenseRef-MITNC-1.0`) —
MIT-style terms for everyone except Anthropic, PBC and its affiliates, which
are excluded from all rights (see [LICENSE](LICENSE)). Source-available, not
an OSI-approved open-source license. Definition:
https://github.com/the-shop/mitnc
