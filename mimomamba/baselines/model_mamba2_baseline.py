"""
Mamba-2 (SSD) Baseline  —  Pure PyTorch Re-implementation
==========================================================

Faithful re-implementation of the Mamba-2 architecture
(Structured State Space Duality) from:

    Dao & Gu, "Transformers are SSMs: Generalized Models and Efficient
    Algorithms Through Structured State Space Duality", ICML 2024.

Official repository: https://github.com/state-spaces/mamba

This file is a self-contained, pure-PyTorch version that does NOT
depend on the mamba_ssm package, causal_conv1d, Triton kernels, or
einops.  It is intended as a fair comparison baseline.

Key architectural features:
  1. Multi-head SSM with headdim grouping
  2. Diagonal A matrix (log-parameterized, S4D-Real style)
  3. Input-dependent (selective) B, C via grouped projections
  4. Input-dependent dt via per-head bias
  5. D "skip" connection
  6. Gated RMSNorm before output projection
  7. Causal depthwise conv1d on [x, B, C] branch

With Inference Cache support.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from ..cache import MambaLayerCache, MambaInferenceCache


# =========================================================================
# Helpers
# =========================================================================

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GatedRMSNorm(nn.Module):
    """RMSNorm with multiplicative gate: norm(x) * silu(z)."""
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, z):
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return normed * F.silu(z)


# =========================================================================
# Core SSD Scan (pure PyTorch, chunked)
# =========================================================================

def ssd_scan_chunked(
    x: torch.Tensor,       # (B, nheads, L, headdim)
    dt: torch.Tensor,      # (B, nheads, L)
    A: torch.Tensor,       # (nheads,)  — negative real
    B: torch.Tensor,       # (B, ngroups, L, d_state)
    C: torch.Tensor,       # (B, ngroups, L, d_state)
    D: torch.Tensor,       # (nheads,)
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,  # (B, nheads, headdim, d_state)
    return_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    SSD-style selective scan.

    State per head: h ∈ R^{headdim × d_state}
    Update:  h_{t+1} = diag(exp(A * dt_t)) h_t  +  dt_t * x_t B_t^T
    Output:  y_t = h_t C_t  +  D * x_t
    """
    Bs, nheads, L, headdim = x.shape
    ngroups = B.shape[1]
    d_state = B.shape[-1]
    heads_per_group = nheads // ngroups
    device, dtype = x.device, x.dtype

    # Discretise A:  dA_t = exp(A_h * dt_{h,t})  → (B, nheads, L)
    dA = torch.exp(dt * A.view(1, nheads, 1))  # (B, nheads, L)

    # Expand B, C from groups to heads: (B, nheads, L, d_state)
    B_exp = B.repeat_interleave(heads_per_group, dim=1)  # (B, nheads, L, d_state)
    C_exp = C.repeat_interleave(heads_per_group, dim=1)

    h = (initial_state.clone() if initial_state is not None
         else torch.zeros(Bs, nheads, headdim, d_state, device=device, dtype=dtype))

    n_chunks = (L + chunk_size - 1) // chunk_size
    all_y = []

    for c_i in range(n_chunks):
        s = c_i * chunk_size
        e = min(s + chunk_size, L)
        dA_c = dA[:, :, s:e]          # (B, nheads, chunk)
        dt_c = dt[:, :, s:e]          # (B, nheads, chunk)
        x_c  = x[:, :, s:e]           # (B, nheads, chunk, headdim)
        B_c  = B_exp[:, :, s:e]       # (B, nheads, chunk, d_state)
        C_c  = C_exp[:, :, s:e]       # (B, nheads, chunk, d_state)

        y_chunk = []
        for t in range(e - s):
            # h: (B, nheads, headdim, d_state)
            # decay
            h = h * dA_c[:, :, t].unsqueeze(-1).unsqueeze(-1)
            # drive: dt_t * x_t ⊗ B_t  → outer product per head
            #   x_t: (B, nheads, headdim), B_t: (B, nheads, d_state)
            h = h + dt_c[:, :, t].unsqueeze(-1).unsqueeze(-1) * \
                x_c[:, :, t].unsqueeze(-1) * B_c[:, :, t].unsqueeze(-2)
            h = torch.clamp(h, -10.0, 10.0)
            # readout:  y_t = h @ C_t + D * x_t
            y_t = (h * C_c[:, :, t].unsqueeze(-2)).sum(-1)  # (B, nheads, headdim)
            y_chunk.append(y_t)

        all_y.append(torch.stack(y_chunk, dim=2))  # (B, nheads, chunk, headdim)

    y = torch.cat(all_y, dim=2)  # (B, nheads, L, headdim)
    # D skip
    y = y + D.view(1, nheads, 1, 1) * x
    return (y, h) if return_final_state else (y, None)


def ssd_scan_step(
    x_t: torch.Tensor,        # (B, nheads, headdim)
    dt_t: torch.Tensor,        # (B, nheads)
    A: torch.Tensor,           # (nheads,)
    B_t: torch.Tensor,         # (B, nheads, d_state)
    C_t: torch.Tensor,         # (B, nheads, d_state)
    D: torch.Tensor,           # (nheads,)
    ssm_state: torch.Tensor,   # (B, nheads, headdim, d_state) — mutated in place
) -> torch.Tensor:
    dA = torch.exp(dt_t * A.view(1, -1))  # (B, nheads)
    ssm_state.mul_(dA.unsqueeze(-1).unsqueeze(-1))
    ssm_state.add_(
        dt_t.unsqueeze(-1).unsqueeze(-1) *
        x_t.unsqueeze(-1) * B_t.unsqueeze(-2)
    )
    ssm_state.clamp_(-10.0, 10.0)
    y = (ssm_state * C_t.unsqueeze(-2)).sum(-1) + D.view(1, -1, 1) * x_t
    return y


# =========================================================================
# Mamba2Block
# =========================================================================

class Mamba2Block(nn.Module):
    """
    Single Mamba-2 layer (SSD) — pure PyTorch.

    Architecture (following the official implementation):
      in_proj →  [z | x | B | C | dt]
      conv1d on [x, B, C]
      SSD scan
      GatedRMSNorm(y, z)
      out_proj
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        A_init_range: Tuple[float, float] = (1.0, 16.0),
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        chunk_size: int = 64,
        bias: bool = False,
        conv_bias: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        self.headdim = headdim
        self.chunk_size = chunk_size

        # Ensure d_inner is divisible by headdim
        if self.d_inner % headdim != 0:
            self.d_inner = ((self.d_inner // headdim) + 1) * headdim
        self.nheads = self.d_inner // self.headdim
        self.ngroups = ngroups

        # Projection: [z, x, B, C, dt]
        d_in_proj = (2 * self.d_inner
                     + 2 * self.ngroups * self.d_state
                     + self.nheads)
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=bias)

        # Causal depthwise conv on [x, B, C]
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            conv_dim, conv_dim, kernel_size=d_conv,
            groups=conv_dim, padding=d_conv - 1, bias=conv_bias,
        )
        self.act = nn.SiLU()

        # dt bias (log-space init)
        dt = torch.exp(
            torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # A (diagonal, log-parameterized)
        A = torch.empty(self.nheads).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # D skip
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.D._no_weight_decay = True

        # Gated norm
        self.norm = GatedRMSNorm(self.d_inner)

        # Output
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    # ---- cache -----------------------------------------------------------

    def allocate_inference_cache(self, batch_size, device, dtype=torch.float32):
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        return MambaLayerCache(
            conv_state=torch.zeros(batch_size, conv_dim, self.d_conv,
                                   device=device, dtype=dtype),
            ssm_state=torch.zeros(batch_size, self.nheads, self.headdim,
                                  self.d_state, device=device, dtype=dtype),
        )

    # ---- full-sequence ---------------------------------------------------

    def forward(self, u: torch.Tensor,
                cache: Optional[MambaLayerCache] = None) -> torch.Tensor:
        B, L, _ = u.shape
        zxbcdt = self.in_proj(u)  # (B, L, d_in_proj)

        # Split
        z, x, Bp, Cp, dt_raw = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner,
             self.ngroups * self.d_state,
             self.ngroups * self.d_state,
             self.nheads],
            dim=-1,
        )

        # Conv on [x, B, C]
        xBC = torch.cat([x, Bp, Cp], dim=-1)       # (B, L, conv_dim)
        xBC_t = xBC.transpose(1, 2)                 # (B, conv_dim, L)
        xBC_conv = self.conv1d(xBC_t)[:, :, :L]     # causal trim

        if cache is not None:
            if L >= self.d_conv:
                cache.conv_state.copy_(xBC_t[:, :, -self.d_conv:])
            else:
                cache.conv_state.copy_(F.pad(xBC_t, (self.d_conv - L, 0)))

        xBC_conv = self.act(xBC_conv.transpose(1, 2))  # (B, L, conv_dim)
        x_c, B_c, C_c = torch.split(
            xBC_conv,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        # Reshape for SSD scan
        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt_raw + self.dt_bias)  # (B, L, nheads)

        x_heads = x_c.view(B, L, self.nheads, self.headdim).permute(0, 2, 1, 3)
        dt_heads = dt.permute(0, 2, 1)
        B_groups = B_c.view(B, L, self.ngroups, self.d_state).permute(0, 2, 1, 3)
        C_groups = C_c.view(B, L, self.ngroups, self.d_state).permute(0, 2, 1, 3)

        init = (cache.ssm_state
                if (cache is not None and cache.ssm_state.abs().sum() > 0)
                else None)
        y_heads, h_final = ssd_scan_chunked(
            x_heads, dt_heads, A, B_groups, C_groups, self.D,
            chunk_size=self.chunk_size, initial_state=init,
            return_final_state=(cache is not None),
        )
        if cache is not None and h_final is not None:
            cache.ssm_state.copy_(h_final)

        # (B, nheads, L, headdim) → (B, L, d_inner)
        y = y_heads.permute(0, 2, 1, 3).reshape(B, L, self.d_inner)

        # Gated norm + out
        y = self.norm(y, z)
        return self.out_proj(y)

    # ---- single-token step -----------------------------------------------

    def step(self, u_t: torch.Tensor,
             cache: MambaLayerCache) -> torch.Tensor:
        squeeze = u_t.dim() == 2
        if not squeeze:
            u_t = u_t.squeeze(1)

        zxbcdt = self.in_proj(u_t)
        z, x, Bp, Cp, dt_raw = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner,
             self.ngroups * self.d_state,
             self.ngroups * self.d_state,
             self.nheads],
            dim=-1,
        )

        # Conv step
        xBC = torch.cat([x, Bp, Cp], dim=-1)
        cache.conv_state.copy_(torch.roll(cache.conv_state, -1, dims=-1))
        cache.conv_state[:, :, -1] = xBC
        xBC_conv = (cache.conv_state * self.conv1d.weight.squeeze(1)).sum(dim=-1)
        if self.conv1d.bias is not None:
            xBC_conv = xBC_conv + self.conv1d.bias
        xBC_conv = self.act(xBC_conv)

        x_c, B_c, C_c = torch.split(
            xBC_conv,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt_raw + self.dt_bias)  # (B, nheads)

        Bs = u_t.shape[0]
        x_h = x_c.view(Bs, self.nheads, self.headdim)
        heads_per_group = self.nheads // self.ngroups
        B_h = B_c.view(Bs, self.ngroups, self.d_state).repeat_interleave(heads_per_group, dim=1)
        C_h = C_c.view(Bs, self.ngroups, self.d_state).repeat_interleave(heads_per_group, dim=1)

        y_h = ssd_scan_step(x_h, dt, A, B_h, C_h, self.D, cache.ssm_state)

        y = y_h.reshape(Bs, self.d_inner)
        y = self.norm(y, z)
        y = self.out_proj(y)
        return y if squeeze else y.unsqueeze(1)


# =========================================================================
# Residual wrapper + Full model
# =========================================================================

class Mamba2ResidualBlock(nn.Module):
    def __init__(self, d_model, d_state=64, d_conv=4, expand=2,
                 headdim=64, ngroups=1, dropout=0.1, chunk_size=64):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mamba2 = Mamba2Block(
            d_model, d_state=d_state, d_conv=d_conv, expand=expand,
            headdim=headdim, ngroups=ngroups, chunk_size=chunk_size,
        )
        self.dropout = nn.Dropout(dropout)

    def allocate_inference_cache(self, batch_size, device, dtype=torch.float32):
        return self.mamba2.allocate_inference_cache(batch_size, device, dtype)

    def forward(self, x, cache=None):
        return x + self.dropout(self.mamba2(self.norm(x), cache=cache))

    def step(self, x_t, cache):
        if x_t.dim() == 3:
            return x_t + self.mamba2.step(self.norm(x_t), cache)
        return x_t + self.mamba2.step(
            self.norm(x_t.unsqueeze(1)).squeeze(1), cache)


class Mamba2Model(nn.Module):
    """
    Multi-layer Mamba-2 model with inference cache.
    """
    def __init__(self, d_model=64, n_layers=4, d_state=64, d_conv=4,
                 expand=2, headdim=64, ngroups=1, dropout=0.1,
                 chunk_size=64):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        # Auto-adjust headdim if needed
        d_inner = int(expand * d_model)
        if d_inner % headdim != 0:
            d_inner = ((d_inner // headdim) + 1) * headdim
        actual_headdim = headdim
        # Make sure headdim doesn't exceed d_inner
        if actual_headdim > d_inner:
            actual_headdim = d_inner

        self.layers = nn.ModuleList([
            Mamba2ResidualBlock(d_model, d_state, d_conv, expand,
                               actual_headdim, ngroups, dropout, chunk_size)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)

    def allocate_inference_cache(self, batch_size, device=None,
                                 dtype=torch.float32):
        if device is None:
            device = next(self.parameters()).device
        return MambaInferenceCache(
            layer_caches=[l.allocate_inference_cache(batch_size, device, dtype)
                          for l in self.layers],
            seqlen_offset=0,
        )

    def forward(self, x, cache=None):
        for i, layer in enumerate(self.layers):
            x = layer(x, cache=cache.layer_caches[i] if cache else None)
        x = self.norm_f(x)
        if cache is not None:
            cache.seqlen_offset += x.shape[1]
        return x

    def step(self, x_t, cache):
        for i, layer in enumerate(self.layers):
            x_t = layer.step(x_t, cache.layer_caches[i])
        x_t = (self.norm_f(x_t.unsqueeze(1)).squeeze(1)
               if x_t.dim() == 2 else self.norm_f(x_t))
        cache.seqlen_offset += 1
        return x_t

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_mamba2_model(d_model=64, n_layers=4, d_state=64, d_conv=4,
                        expand=2, headdim=64, ngroups=1, dropout=0.1,
                        chunk_size=64, **kwargs):
    return Mamba2Model(d_model, n_layers, d_state, d_conv, expand,
                       headdim, ngroups, dropout, chunk_size)


# =========================================================================
if __name__ == '__main__':
    import time as _time
    print("=" * 70)
    print("Mamba-2 (SSD) Pure PyTorch Baseline Test")
    print("=" * 70)

    B, L, D = 8, 64, 64
    d_state, n_layers = 16, 4
    headdim = 16  # so nheads = d_inner / headdim
    print(f"\nConfig: B={B}, L={L}, D={D}, d_state={d_state}, headdim={headdim}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = create_mamba2_model(
        d_model=D, n_layers=n_layers, d_state=d_state,
        expand=2, headdim=headdim, chunk_size=16,
    ).to(device)
    print(f"Parameters: {model.count_parameters():,}")
    x = torch.randn(B, L, D, device=device)

    y = model(x)
    y.sum().backward()
    print(f"\n[Normal] Output: {y.shape}  Grad OK")
    model.zero_grad()

    model.eval()
    with torch.no_grad():
        y_ref = model(x)
        cache = model.allocate_inference_cache(B, device=device)
        _ = model.forward(x[:, :-1], cache=cache)
        y_last = model.step(x[:, -1:], cache=cache)
        diff = (y_ref[:, -1:] - y_last).abs().max().item()
        print(f"[Cache]  Max diff: {diff:.6e}")
        assert diff < 1e-4, f"Mismatch: {diff}"
        print("[Cache]  PASSED!")

    long_L = 256
    x_long = torch.randn(B, long_L, D, device=device)
    with torch.no_grad():
        t0 = _time.time()
        for t in range(1, long_L + 1):
            _ = model(x_long[:, :t])
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t_no = _time.time() - t0

        t0 = _time.time()
        cache = model.allocate_inference_cache(B, device=device)
        _ = model.forward(x_long[:, :1], cache=cache)
        for t in range(1, long_L):
            _ = model.step(x_long[:, t:t + 1], cache=cache)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t_yes = _time.time() - t0

    print(f"\n[Speed] {long_L} steps: no-cache={t_no:.3f}s  "
          f"cache={t_yes:.3f}s  speedup={t_no / t_yes:.1f}x")
    print("\n" + "=" * 70 + "\nAll tests passed!\n" + "=" * 70)
