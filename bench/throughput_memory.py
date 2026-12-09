"""Memory / throughput profile (paper Tables 10 and 11).

Protocol: FP32, batch size 8, single GPU, 5 warm-up + 20 timed iterations.
Train numbers are forward+backward with autograd; inference numbers are a
no-grad forward.  Absolute timings are hardware-dependent; memory scales are
the hardware-independent part of the claim.

    python -m bench.throughput_memory --device cuda
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from mimomamba import MIMOConfig, MIMOMamba
from mimomamba.baselines import Mamba2Model

SEQ_LENGTHS = (256, 512, 1024, 2048, 4096)
WIDTHS = (64, 128, 256)


class TransformerBaseline(nn.Module):
    def __init__(self, d_model: int, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, 0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        return self.out_proj(self.encoder(self.in_proj(x)))


def build(name: str, d_model: int, d_state: int = 16) -> nn.Module:
    if name == "mimo_fast":
        return MIMOMamba(MIMOConfig(d_model=d_model, n_layers=2, n_heads=4,
                                    d_state=d_state, poly_degree=4, expand_factor=2,
                                    dropout=0.0, low_rank=4, backend="parallel"))
    if name == "mimo_memory":
        return MIMOMamba(MIMOConfig(d_model=d_model, n_layers=2, n_heads=4,
                                    d_state=d_state, poly_degree=4, expand_factor=2,
                                    dropout=0.0, low_rank=4, backend="coeff"))
    if name == "mimo_memory_vectorized":
        return MIMOMamba(MIMOConfig(d_model=d_model, n_layers=2, n_heads=4,
                                    d_state=d_state, poly_degree=4, expand_factor=2,
                                    dropout=0.0, low_rank=4, backend="coeff",
                                    scan_backend="vectorized"))
    if name == "mimo_memory_graph":
        return MIMOMamba(MIMOConfig(d_model=d_model, n_layers=2, n_heads=4,
                                    d_state=d_state, poly_degree=4, expand_factor=2,
                                    dropout=0.0, low_rank=4, backend="coeff"))
    if name == "mamba2":
        return Mamba2Model(d_model=d_model, n_layers=2, d_state=d_state,
                           d_conv=4, expand=2, headdim=min(16, 2 * d_model),
                           ngroups=1, dropout=0.0, chunk_size=64)
    if name == "transformer":
        return TransformerBaseline(d_model)
    raise ValueError(name)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time(fn, warmup: int, iters: int, device: torch.device) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    if device.type == "cuda":
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn()
            ends[i].record()
        _sync(device)
        return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))
    import time
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def profile(model: nn.Module, batch: int, seq_len: int, d_model: int,
            device: torch.device, iters: int = 20,
            graph: bool = False) -> Dict[str, Optional[float]]:
    model = model.to(device)
    if graph and device.type == "cuda" and seq_len <= 1024:
        model.enable_cuda_graphs(batch, seq_len, max_len=1024)
    x = torch.randn(batch, seq_len, d_model, device=device)

    torch.cuda.empty_cache() if device.type == "cuda" else None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def train_step():
        model.zero_grad(set_to_none=True)
        model(x).sum().backward()

    t_train = _time(train_step, 3, iters, device)
    train_mem = (torch.cuda.max_memory_allocated() / 1e6
                 if device.type == "cuda" else None)

    model.zero_grad(set_to_none=True)
    del x
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    x = torch.randn(batch, seq_len, d_model, device=device)
    with torch.no_grad():
        t_infer = _time(lambda: model(x), 5, iters, device)
        infer_mem = (torch.cuda.max_memory_allocated() / 1e6
                     if device.type == "cuda" else None)

    del x, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"train_mem_mb": train_mem, "train_ms": t_train,
            "infer_mem_mb": infer_mem, "infer_ms": t_infer}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--models", default="mimo_fast,mimo_memory,mamba2,transformer")
    parser.add_argument("--output", default="./results/throughput_memory.json")
    args = parser.parse_args()

    device = torch.device(args.device)
    names = args.models.split(",")
    rows: List[Dict] = []

    print(f"device={device} batch={args.batch} dtype=fp32 d_state={args.d_state}")
    print(f"\n{'model':<16}{'seq':>6}{'dim':>5}{'train MB':>10}{'train ms':>10}"
          f"{'infer MB':>10}{'infer ms':>10}")
    for d_model in (64,):
        for seq_len in SEQ_LENGTHS:
            for name in names:
                try:
                    r = profile(build(name, d_model, args.d_state), args.batch,
                                seq_len, d_model, device, args.iters,
                                graph=name.endswith("_graph"))
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    torch.cuda.empty_cache()
                    r = {"train_mem_mb": None, "train_ms": None,
                         "infer_mem_mb": None, "infer_ms": None, "oom": True}
                row = {"model": name, "seq_len": seq_len, "d_model": d_model, **r}
                rows.append(row)
                print(f"{name:<16}{seq_len:>6}{d_model:>5}"
                      f"{_fmt(r['train_mem_mb']):>10}{_fmt(r['train_ms']):>10}"
                      f"{_fmt(r['infer_mem_mb']):>10}{_fmt(r['infer_ms']):>10}")

    print(f"\n{'model':<16}{'seq':>6}{'dim':>5}{'train MB':>10}{'train ms':>10}"
          f"{'infer MB':>10}{'infer ms':>10}")
    for d_model in WIDTHS:
        for name in names:
            try:
                r = profile(build(name, d_model, args.d_state), args.batch,
                            1024, d_model, device, args.iters,
                            graph=name.endswith("_graph"))
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                torch.cuda.empty_cache()
                r = {"train_mem_mb": None, "train_ms": None,
                     "infer_mem_mb": None, "infer_ms": None, "oom": True}
            row = {"model": name, "seq_len": 1024, "d_model": d_model, **r}
            rows.append(row)
            print(f"{name:<16}{1024:>6}{d_model:>5}"
                  f"{_fmt(r['train_mem_mb']):>10}{_fmt(r['train_ms']):>10}"
                  f"{_fmt(r['infer_mem_mb']):>10}{_fmt(r['infer_ms']):>10}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "rows": rows}, f, indent=2)
    print(f"\nsaved {args.output}")


def _fmt(v: Optional[float]) -> str:
    return "OOM" if v is None else f"{v:.1f}"


if __name__ == "__main__":
    main()
