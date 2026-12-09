"""CUDA Graph wrapper for one coefficient-space scan (training path).

The graph covers the whole pure-tensor scan for one captured (batch, length)
shape.  ``make_graphed_callables`` copies dynamic inputs into static buffers
and routes input gradients back into the caller's autograd graph, so
projections, the base-matrix stabilization and dropout stay eager.  Any other
shape, or a stateful call, falls back to the eager path.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Sequence

import torch


class GraphScanError(RuntimeError):
    pass


class ScanGraph:
    def __init__(self, label: str = "", chunk: int = 128):
        self.label = label
        self.chunk = chunk
        self._graphed: Optional[Callable] = None
        self._samples: Optional[Sequence[torch.Tensor]] = None
        self.build_s: Optional[float] = None

    def _scan_y(self, A_powers, gram, alpha, beta, gamma, u, dt, h0):
        from .scan_vectorized import coeff_scan_vectorized

        y, _ = coeff_scan_vectorized(A_powers, gram, alpha, beta, gamma, u, dt,
                                     h0, chunk=self.chunk)
        return y

    def build(self, A_powers: torch.Tensor, gram: torch.Tensor, alpha: torch.Tensor,
              beta: torch.Tensor, gamma: torch.Tensor, u: torch.Tensor,
              dt: torch.Tensor, h0: torch.Tensor) -> "ScanGraph":
        if A_powers.device.type != "cuda":
            raise GraphScanError(f"{self.label}: CUDA graphs require CUDA tensors")
        grads = (True, True, True, True, True, True, True, False)
        samples = tuple(
            torch.zeros_like(t, requires_grad=needs_grad)
            for t, needs_grad in zip(
                (A_powers, gram, alpha, beta, gamma, u, dt, h0), grads)
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self._graphed = torch.cuda.make_graphed_callables(self._scan_y, samples)
        self.build_s = time.perf_counter() - t0
        self._samples = samples
        return self

    def matches(self, A_powers, gram, alpha, beta, gamma, u, dt) -> bool:
        if self._samples is None:
            return False
        current = (A_powers, gram, alpha, beta, gamma, u, dt)
        return all(t.shape == s.shape and t.dtype == s.dtype and t.device == s.device
                   for t, s in zip(current, self._samples[:7]))

    def __call__(self, A_powers, gram, alpha, beta, gamma, u, dt, h0=None) -> torch.Tensor:
        if self._graphed is None:
            raise GraphScanError(f"{self.label}: graph not built")
        if h0 is None:
            h0 = self._samples[-1]
        for name, tensor, sample in zip(
                ("A_powers", "gram", "alpha", "beta", "gamma", "u", "dt", "h0"),
                (A_powers, gram, alpha, beta, gamma, u, dt, h0), self._samples):
            if tensor.shape != sample.shape or tensor.dtype != sample.dtype \
                    or tensor.device != sample.device:
                raise GraphScanError(
                    f"{self.label}: {name} changed shape/dtype/device from capture")
        return self._graphed(A_powers, gram, alpha, beta, gamma, u, dt, h0)

    def meta(self) -> Dict[str, object]:
        if self._samples is None:
            return {"label": self.label, "built": False}
        return {"label": self.label, "built": True,
                "build_s": round(self.build_s or 0.0, 4),
                "shapes": [tuple(s.shape) for s in self._samples]}


def enable_cuda_graphs(model: torch.nn.Module, batch_size: int, seq_len: int,
                       max_len: int = 512, chunk: int = 128) -> list:
    """Attach one scan graph per coefficient-space core.

    Call after the model is on the device.  Sequences longer than ``max_len``
    are skipped: the captured graph would contain ``seq_len`` steps and its
    launch overhead outweighs the benefit at very long lengths.
    """
    from ..model import MIMOMambaSSM

    cores = [m for m in model.modules() if isinstance(m, MIMOMambaSSM)
             and m.backend == "coeff"]
    stats = []
    for i, core in enumerate(cores):
        if seq_len > max_len:
            stats.append({"core": i, "skipped": f"seq_len {seq_len} > {max_len}"})
            continue

        def zeros(*shape):
            return torch.zeros(*shape, device=next(core.parameters()).device,
                               dtype=next(core.parameters()).dtype)

        H, K, D = core.n_heads, core.n_coeffs, core.d_state
        graph = ScanGraph(label=f"core{i}", chunk=chunk)
        graph.build(
            zeros(H, K, D, D), zeros(H, K, K),
            zeros(batch_size, H, seq_len, K), zeros(batch_size, H, seq_len, K),
            zeros(batch_size, H, seq_len, K), zeros(batch_size, H, seq_len, D),
            zeros(batch_size, H, seq_len), zeros(batch_size, H, D),
        )
        core._scan_graph = graph
        stats.append(graph.meta())
    return stats
