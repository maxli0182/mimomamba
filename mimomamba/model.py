"""MIMOMamba model: matrix-polynomial MIMO state-space blocks.

One model, one base parameterization, two algebraically equivalent execution
strategies:

* ``backend="parallel"`` materializes ``A_t, B_t, C_t`` for the whole sequence
  (the paper's parallel / throughput-oriented variant).
* ``backend="coeff"`` evaluates the same recurrence in the polynomial
  coefficient space, never forming a D x D time-varying matrix (the paper's
  memory-optimized variant).

Both paths implement the reference update

    h_t = (I + dt_t * A_t / max(||A_t||_F, 1)) h_{t-1} + dt_t * B_t u_t
    y_t = C_t h_t,        h_t clamped to [-10, 10]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import StructuredLowRankBase
from .cache import MambaLayerCache, MambaInferenceCache
from .scan import base_powers, coeff_scan, coeff_step, power_gram

BACKENDS = ("parallel", "coeff")


@dataclass
class MIMOConfig:
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 4
    d_state: int = 32
    poly_degree: int = 4
    expand_factor: int = 1
    d_conv: int = 4
    dropout: float = 0.0
    use_mix: bool = True
    mix_type: str = "gated"
    share_A: bool = False
    low_rank: int = 4
    chunk_size: int = 16
    backend: str = "parallel"
    scan_backend: str = "torch"

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.scan_backend not in ("torch", "vectorized"):
            raise ValueError(f"unknown scan_backend {self.scan_backend!r}")
        if self.poly_degree < 1:
            raise ValueError("poly_degree must be >= 1")

    @property
    def n_coeffs(self) -> int:
        return self.poly_degree + 1


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MIMOMambaSSM(nn.Module):
    """Multi-head MIMO SSM core with a shared polynomial algebra per head."""

    def __init__(self, d_input: int, config: MIMOConfig):
        super().__init__()
        self.d_input = d_input
        self.n_heads = config.n_heads
        self.d_state = config.d_state
        self.n_coeffs = config.n_coeffs
        self.share_A = config.share_A
        self.backend = config.backend
        self.scan_backend = config.scan_backend
        self._scan_graph = None

        if config.share_A:
            self.A_base = StructuredLowRankBase(config.d_state, config.low_rank)
        else:
            self.A_bases = nn.ModuleList([
                StructuredLowRankBase(config.d_state, config.low_rank)
                for _ in range(config.n_heads)
            ])

        self.in_proj = nn.Linear(d_input, config.n_heads * config.d_state, bias=False)
        self.out_proj = nn.Linear(config.n_heads * config.d_state, d_input, bias=False)
        self.coef_proj_A = nn.Linear(d_input, config.n_heads * self.n_coeffs, bias=False)
        self.coef_proj_B = nn.Linear(d_input, config.n_heads * self.n_coeffs, bias=False)
        self.coef_proj_C = nn.Linear(d_input, config.n_heads * self.n_coeffs, bias=False)
        self.dt_proj = nn.Linear(d_input, config.n_heads, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.coef_proj_A, self.coef_proj_B, self.coef_proj_C):
            nn.init.xavier_uniform_(proj.weight, gain=0.1)
        nn.init.xavier_uniform_(self.in_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.5)
        nn.init.normal_(self.dt_proj.weight, std=0.01)

        dt_min, dt_max = 1e-3, 1e-1
        dt_init = torch.exp(
            torch.rand(self.n_heads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt_init + torch.log(-torch.expm1(-dt_init)))

    # ------------------------------------------------------------------ utils

    def _base_matrices(self) -> torch.Tensor:
        if self.share_A:
            return self.A_base.stabilized().unsqueeze(0).expand(self.n_heads, -1, -1)
        return torch.stack([base.stabilized() for base in self.A_bases])

    def _project(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """x: [B, L, d_input] -> projections in [B, H, L, ...] layout."""
        B, L, _ = x.shape
        H, D, K = self.n_heads, self.d_state, self.n_coeffs

        dt = F.softplus(self.dt_proj(x)).permute(0, 2, 1)                    # [B,H,L]
        u = self.in_proj(x).view(B, L, H, D).permute(0, 2, 1, 3)             # [B,H,L,D]
        alpha = (torch.tanh(self.coef_proj_A(x)) * 0.5).view(B, L, H, K).permute(0, 2, 1, 3)
        beta = (torch.tanh(self.coef_proj_B(x)) * 0.5).view(B, L, H, K).permute(0, 2, 1, 3)
        gamma = (torch.tanh(self.coef_proj_C(x)) * 0.5).view(B, L, H, K).permute(0, 2, 1, 3)
        return dt, u, alpha, beta, gamma

    # --------------------------------------------------------------- backends

    def _forward_parallel(
        self,
        A_powers: torch.Tensor,
        dt: torch.Tensor,
        u: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        h0: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, L, _ = alpha.shape
        D = self.d_state
        device, dtype = alpha.device, alpha.dtype

        A_t = torch.einsum("bhlp,hpij->bhlij", alpha, A_powers)
        B_t = torch.einsum("bhlp,hpij->bhlij", beta, A_powers)
        C_t = torch.einsum("bhlp,hpij->bhlij", gamma, A_powers)

        A_norm = torch.norm(A_t, dim=(-2, -1), keepdim=True).clamp(min=1.0)
        eye = torch.eye(D, device=device, dtype=dtype)
        A_bar = eye + dt.unsqueeze(-1).unsqueeze(-1) * (A_t / A_norm)
        B_bar_u = dt.unsqueeze(-1) * torch.einsum("bhlij,bhlj->bhli", B_t, u)

        h = (h0.clone() if h0 is not None
             else torch.zeros(B, H, D, device=device, dtype=dtype))
        hs = []
        for t in range(L):
            h = torch.einsum("bhij,bhj->bhi", A_bar[:, :, t], h) + B_bar_u[:, :, t]
            h = h.clamp(-10.0, 10.0)
            hs.append(h)

        Hs = torch.stack(hs, dim=2)
        y = torch.einsum("bhlij,bhlj->bhli", C_t, Hs)
        return y, Hs[:, :, -1]

    def _forward_coeff(
        self,
        A_powers: torch.Tensor,
        gram: torch.Tensor,
        dt: torch.Tensor,
        u: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        h0: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.scan_backend == "vectorized":
            from .accel.scan_vectorized import coeff_scan_vectorized
            return coeff_scan_vectorized(A_powers, gram, alpha, beta, gamma, u, dt, h0)
        return coeff_scan(A_powers, gram, alpha, beta, gamma, u, dt, h0)

    # ----------------------------------------------------------------- public

    def forward(
        self,
        x: torch.Tensor,
        ssm_state: Optional[torch.Tensor] = None,
        return_final_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L, _ = x.shape
        dt, u, alpha, beta, gamma = self._project(x)

        A_bases = self._base_matrices()
        A_powers = base_powers(A_bases, self.n_coeffs)

        if self.backend == "parallel":
            y, h_last = self._forward_parallel(
                A_powers, dt, u, alpha, beta, gamma, ssm_state)
        else:
            gram = power_gram(A_powers)
            graph = self._scan_graph
            graph_ok = (graph is not None and self.training
                        and torch.is_grad_enabled() and ssm_state is None
                        and not return_final_state and graph.matches(
                            A_powers, gram, alpha, beta, gamma, u, dt))
            if graph_ok:
                y = graph(A_powers, gram, alpha, beta, gamma, u, dt, None)
                h_last = None
            else:
                y, h_last = self._forward_coeff(
                    A_powers, gram, dt, u, alpha, beta, gamma, ssm_state)

        y = y.permute(0, 2, 1, 3).reshape(B, L, self.n_heads * self.d_state)
        y = self.out_proj(y)
        return (y, h_last) if return_final_state else (y, None)

    def step(self, x_t: torch.Tensor, ssm_state: torch.Tensor) -> torch.Tensor:
        B = x_t.shape[0]
        H, D, K = self.n_heads, self.d_state, self.n_coeffs

        dt = F.softplus(self.dt_proj(x_t))                                   # [B,H]
        u = self.in_proj(x_t).view(B, H, D)
        alpha = (torch.tanh(self.coef_proj_A(x_t)) * 0.5).view(B, H, K)
        beta = (torch.tanh(self.coef_proj_B(x_t)) * 0.5).view(B, H, K)
        gamma = (torch.tanh(self.coef_proj_C(x_t)) * 0.5).view(B, H, K)

        A_powers = base_powers(self._base_matrices(), K)
        gram = power_gram(A_powers)

        y, h_new = coeff_step(A_powers, gram, alpha, beta, gamma, u, dt, ssm_state)
        ssm_state.copy_(h_new)

        y = y.reshape(B, H * D)
        return self.out_proj(y)


class MultiHeadMIMO(nn.Module):
    """SSM plus the post-recurrence channel mixer."""

    def __init__(self, d_input: int, config: MIMOConfig):
        super().__init__()
        self.use_mix = config.use_mix
        self.mix_type = config.mix_type
        self.ssm = MIMOMambaSSM(d_input, config)

        if config.use_mix:
            if config.mix_type == "ffn":
                self.mix = nn.Sequential(
                    nn.Linear(d_input, d_input * 2), nn.GELU(), nn.Linear(d_input * 2, d_input))
            elif config.mix_type == "linear":
                self.mix = nn.Linear(d_input, d_input)
            elif config.mix_type == "gated":
                self.mix_gate = nn.Linear(d_input, d_input)
                self.mix_value = nn.Linear(d_input, d_input)
            else:
                raise ValueError(f"unknown mix_type {config.mix_type!r}")

    def _apply_mix(self, y: torch.Tensor) -> torch.Tensor:
        if not self.use_mix:
            return y
        if self.mix_type == "gated":
            return y + torch.sigmoid(self.mix_gate(y)) * self.mix_value(y)
        return y + self.mix(y)

    def forward(self, x, ssm_state=None, return_final_state=False):
        y, h_final = self.ssm(x, ssm_state, return_final_state)
        return self._apply_mix(y), h_final

    def step(self, x_t, ssm_state):
        return self._apply_mix(self.ssm.step(x_t, ssm_state))


class MIMOMambaBlock(nn.Module):
    """RMSNorm -> in_proj -> causal conv -> SiLU -> MIMO SSM -> gated output."""

    def __init__(self, config: MIMOConfig):
        super().__init__()
        self.d_model = config.d_model
        self.d_inner = int(config.expand_factor * config.d_model)
        if self.d_inner % config.n_heads != 0:
            self.d_inner = (self.d_inner // config.n_heads + 1) * config.n_heads
        self.d_conv = config.d_conv
        self.n_heads = config.n_heads
        self.d_state = config.d_state

        self.norm = RMSNorm(config.d_model)
        self.in_proj = nn.Linear(config.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=config.d_conv,
            groups=self.d_inner, padding=config.d_conv - 1, bias=True)
        self.ssm = MultiHeadMIMO(self.d_inner, config)
        self.out_proj = nn.Linear(self.d_inner, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.act = nn.SiLU()

    def forward(self, x, cache=None):
        B, L, _ = x.shape
        residual = x
        x = self.norm(x)
        x_b, z = self.in_proj(x).chunk(2, dim=-1)

        x_pre = x_b.transpose(1, 2)
        x_conv = self.conv1d(x_pre)[:, :, :L]
        if cache is not None:
            if L >= self.d_conv:
                cache.conv_state.copy_(x_pre[:, :, -self.d_conv:])
            else:
                cache.conv_state.copy_(F.pad(x_pre, (self.d_conv - L, 0)))
        x_conv = self.act(x_conv.transpose(1, 2))

        y, h_final = self.ssm(
            x_conv,
            ssm_state=cache.ssm_state if cache is not None else None,
            return_final_state=(cache is not None))
        if cache is not None and h_final is not None:
            cache.ssm_state.copy_(h_final)

        return self.dropout(self.out_proj(y * self.act(z))) + residual

    def step(self, x_t, cache):
        squeeze = x_t.dim() == 2
        if not squeeze:
            x_t = x_t.squeeze(1)
        residual = x_t

        x_t = self.norm(x_t.unsqueeze(1)).squeeze(1)
        x_b, z = self.in_proj(x_t).chunk(2, dim=-1)

        cache.conv_state.copy_(torch.roll(cache.conv_state, -1, dims=-1))
        cache.conv_state[:, :, -1] = x_b
        x_conv = (cache.conv_state * self.conv1d.weight.squeeze(1)).sum(-1)
        if self.conv1d.bias is not None:
            x_conv = x_conv + self.conv1d.bias
        x_conv = self.act(x_conv)

        y = self.ssm.step(x_conv, cache.ssm_state)
        y = self.out_proj(y * self.act(z)) + residual
        return y if squeeze else y.unsqueeze(1)

    def allocate_inference_cache(self, batch_size, device, dtype=torch.float32):
        return MambaLayerCache(
            conv_state=torch.zeros(batch_size, self.d_inner, self.d_conv,
                                   device=device, dtype=dtype),
            ssm_state=torch.zeros(batch_size, self.n_heads, self.d_state,
                                  device=device, dtype=dtype),
        )


class MIMOMamba(nn.Module):
    """Stack of MIMOMamba blocks with a final RMSNorm and output projection."""

    def __init__(self, config: MIMOConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([MIMOMambaBlock(config) for _ in range(config.n_layers)])
        self.norm_f = RMSNorm(config.d_model)
        self.output_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x, cache=None):
        for i, layer in enumerate(self.layers):
            x = layer(x, cache=cache.layer_caches[i] if cache is not None else None)
        x = self.output_proj(self.norm_f(x))
        if cache is not None:
            cache.seqlen_offset += x.shape[1]
        return x

    def step(self, x_t, cache):
        for i, layer in enumerate(self.layers):
            x_t = layer.step(x_t, cache.layer_caches[i])
        if x_t.dim() == 2:
            x_t = self.norm_f(x_t.unsqueeze(1)).squeeze(1)
        else:
            x_t = self.norm_f(x_t)
        x_t = self.output_proj(x_t)
        cache.seqlen_offset += 1
        return x_t

    def allocate_inference_cache(self, batch_size, device=None, dtype=torch.float32):
        if device is None:
            device = next(self.parameters()).device
        return MambaInferenceCache(
            layer_caches=[
                layer.allocate_inference_cache(batch_size, device, dtype)
                for layer in self.layers
            ],
            seqlen_offset=0,
        )

    def enable_cuda_graphs(self, batch_size: int, seq_len: int, max_len: int = 512) -> list:
        from .accel.graph import enable_cuda_graphs

        return enable_cuda_graphs(self, batch_size, seq_len, max_len=max_len)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_mimomamba(**kwargs) -> MIMOMamba:
    """Shorthand factory: ``create_mimomamba(d_model=32, n_layers=2, ...)``."""
    return MIMOMamba(MIMOConfig(**kwargs))
