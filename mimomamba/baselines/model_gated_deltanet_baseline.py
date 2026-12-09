"""
Gated DeltaNet Baseline  —  Pure PyTorch Re-implementation
============================================================

Faithful re-implementation of the Gated Delta Networks architecture from:

    Yang, Kautz, Hatamizadeh, "Gated Delta Networks: Improving Mamba2
    with Delta Rule", ICLR 2025.
    Official repo: https://github.com/NVlabs/GatedDeltaNet

This file is a self-contained, pure-PyTorch version that does NOT
depend on fla, Triton, or any custom CUDA kernels.
Intended as a fair comparison baseline in SISO mode.

Key architectural features:
  1. Delta rule state update: S = α·S + β·k·(v - S^T k)^T
  2. Gated decay: α_t = exp(g_t) controls state forgetting
  3. Beta gating:  β_t = sigmoid(b_proj(x)) scales delta updates
  4. Short convolutions on q, k, v for local context mixing
  5. L2 normalization on q, k
  6. Output gating: RMSNorm(y) * SiLU(z)

Core recurrence per head (matrix form):
    S ∈ R^{d_k × d_v}   — hidden state
    For each timestep t:
        S  ←  exp(g_t) · S                         (gated decay)
        v' ←  v_t - S^T @ k_t                      (delta correction)
        v' ←  β_t · v'                              (scale)
        S  ←  S + k_t ⊗ v'^T                       (outer-product update)
        o_t =  q_t^T @ S                            (readout)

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
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
                * self.weight)


class GatedRMSNorm(nn.Module):
    """RMSNorm with multiplicative gate: norm(x) * silu(z)."""
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, z):
        normed = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
                  * self.weight)
        return normed * F.silu(z)


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    """L2 normalization along a given dimension."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


# =========================================================================
# Core Gated Delta Rule Scan (pure PyTorch, chunked)
# =========================================================================

def gated_delta_rule_scan_chunked(
    q: torch.Tensor,        # (B, nheads, L, d_k)
    k: torch.Tensor,        # (B, nheads, L, d_k)
    v: torch.Tensor,        # (B, nheads, L, d_v)
    beta: torch.Tensor,     # (B, nheads, L)      — sigmoid-activated
    gk: torch.Tensor,       # (B, nheads, L)      — log-space gate (negative)
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Gated Delta Rule scan — pure PyTorch reference implementation.

    State: S ∈ R^{d_k × d_v} per head.
    Update per timestep t:
        S   = exp(g_t) · S
        v'  = v_t - S^T k_t
        v'  = β_t · v'
        S   = S + k_t v'^T
        o_t = S^T q_t
    """
    Bs, nheads, L, d_k = q.shape
    d_v = v.shape[-1]
    device, dtype = q.device, q.dtype

    # Hidden state: S ∈ R^{B, nheads, d_k, d_v}
    S = (initial_state.clone() if initial_state is not None
         else torch.zeros(Bs, nheads, d_k, d_v, device=device, dtype=dtype))

    n_chunks = (L + chunk_size - 1) // chunk_size
    all_o = []

    for c_i in range(n_chunks):
        s = c_i * chunk_size
        e = min(s + chunk_size, L)

        q_c    = q[:, :, s:e]        # (B, nheads, chunk, d_k)
        k_c    = k[:, :, s:e]        # (B, nheads, chunk, d_k)
        v_c    = v[:, :, s:e]        # (B, nheads, chunk, d_v)
        beta_c = beta[:, :, s:e]     # (B, nheads, chunk)
        gk_c   = gk[:, :, s:e]       # (B, nheads, chunk)

        o_chunk = []
        for t in range(e - s):
            # Gated decay
            decay = torch.exp(gk_c[:, :, t])  # (B, nheads), values in (0, 1)
            S = S * decay.unsqueeze(-1).unsqueeze(-1)

            # Delta correction: v' = v_t - S^T @ k_t
            k_t = k_c[:, :, t]              # (B, nheads, d_k)
            v_t = v_c[:, :, t]              # (B, nheads, d_v)
            # S^T @ k_t: (B, nheads, d_v, d_k) @ (B, nheads, d_k) -> (B, nheads, d_v)
            v_pred = torch.einsum('bhij,bhi->bhj', S, k_t)   # (B, nheads, d_v)
            v_delta = v_t - v_pred                             # (B, nheads, d_v)

            # Scale by beta
            b_t = beta_c[:, :, t].unsqueeze(-1)  # (B, nheads, 1)
            v_delta = v_delta * b_t

            # State update: S += k_t ⊗ v_delta^T
            S = S + torch.einsum('bhi,bhj->bhij', k_t, v_delta)

            # Clamp for numerical stability
            S = torch.clamp(S, -10.0, 10.0)

            # Readout: o_t = S^T @ q_t
            q_t = q_c[:, :, t]              # (B, nheads, d_k)
            o_t = torch.einsum('bhij,bhi->bhj', S, q_t)   # (B, nheads, d_v)
            o_chunk.append(o_t)

        all_o.append(torch.stack(o_chunk, dim=2))  # (B, nheads, chunk, d_v)

    o = torch.cat(all_o, dim=2)  # (B, nheads, L, d_v)
    return (o, S) if return_final_state else (o, None)


def gated_delta_rule_scan_step(
    q_t: torch.Tensor,        # (B, nheads, d_k)
    k_t: torch.Tensor,        # (B, nheads, d_k)
    v_t: torch.Tensor,        # (B, nheads, d_v)
    beta_t: torch.Tensor,     # (B, nheads)
    gk_t: torch.Tensor,       # (B, nheads)
    ssm_state: torch.Tensor,  # (B, nheads, d_k, d_v)  — mutated in-place
) -> torch.Tensor:
    """Single-step gated delta rule for autoregressive inference."""
    # Decay
    decay = torch.exp(gk_t)
    ssm_state.mul_(decay.unsqueeze(-1).unsqueeze(-1))

    # Delta correction
    v_pred = torch.einsum('bhij,bhi->bhj', ssm_state, k_t)
    v_delta = (v_t - v_pred) * beta_t.unsqueeze(-1)

    # Update
    ssm_state.add_(torch.einsum('bhi,bhj->bhij', k_t, v_delta))
    ssm_state.clamp_(-10.0, 10.0)

    # Readout
    return torch.einsum('bhij,bhi->bhj', ssm_state, q_t)


# =========================================================================
# GatedDeltaNetBlock
# =========================================================================

class GatedDeltaNetBlock(nn.Module):
    """
    Single Gated DeltaNet layer (SISO mode) — pure PyTorch.

    Architecture:
      in_proj → [z | x_qkv | beta_raw | gk_raw]
      Short Conv1d on q, k, v for local mixing
      L2 norm on q, k
      Gated delta rule scan
      GatedRMSNorm(y, z)
      out_proj
    """

    def __init__(
        self,
        d_model: int,
        d_k: int = 64,
        d_v: int = 128,
        nheads: int = 4,
        d_conv: int = 4,
        gate_logit_normalizer: float = 8.0,
        chunk_size: int = 64,
    ):
        super().__init__()
        self.d_model = d_model
        self.nheads = nheads
        self.d_k = d_k
        self.d_v = d_v
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.gate_logit_normalizer = gate_logit_normalizer

        # Total inner dim for v branch (used for output gating)
        self.d_inner = nheads * d_v

        # ---- Projections ----
        # q, k: nheads * d_k each;  v: nheads * d_v
        self.q_proj = nn.Linear(d_model, nheads * d_k, bias=False)
        self.k_proj = nn.Linear(d_model, nheads * d_k, bias=False)
        self.v_proj = nn.Linear(d_model, nheads * d_v, bias=False)

        # beta (per-head scalar), gk (per-head scalar)
        self.b_proj = nn.Linear(d_model, nheads, bias=False)
        self.a_proj = nn.Linear(d_model, nheads, bias=False)

        # Output gate (gated RMSNorm path)
        self.g_proj = nn.Linear(d_model, self.d_inner, bias=False)

        # ---- Short conv1d on q, k, v ----
        self.q_conv1d = nn.Conv1d(
            nheads * d_k, nheads * d_k, kernel_size=d_conv,
            groups=nheads * d_k, padding=d_conv - 1, bias=False,
        )
        self.k_conv1d = nn.Conv1d(
            nheads * d_k, nheads * d_k, kernel_size=d_conv,
            groups=nheads * d_k, padding=d_conv - 1, bias=False,
        )
        self.v_conv1d = nn.Conv1d(
            nheads * d_v, nheads * d_v, kernel_size=d_conv,
            groups=nheads * d_v, padding=d_conv - 1, bias=False,
        )

        self.act = nn.SiLU()

        # ---- Gated norm + output ----
        self.norm = GatedRMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    # ---- cache -----------------------------------------------------------

    def allocate_inference_cache(self, batch_size, device, dtype=torch.float32):
        # conv_state stores [q_conv, k_conv, v_conv] concatenated
        total_conv_dim = self.nheads * self.d_k * 2 + self.nheads * self.d_v
        return MambaLayerCache(
            conv_state=torch.zeros(batch_size, total_conv_dim, self.d_conv,
                                   device=device, dtype=dtype),
            ssm_state=torch.zeros(batch_size, self.nheads, self.d_k, self.d_v,
                                  device=device, dtype=dtype),
        )

    # ---- full-sequence ---------------------------------------------------

    def forward(self, u: torch.Tensor,
                cache: Optional[MambaLayerCache] = None) -> torch.Tensor:
        B, L, _ = u.shape

        # Projections
        q = self.q_proj(u)                # (B, L, nheads * d_k)
        k = self.k_proj(u)                # (B, L, nheads * d_k)
        v = self.v_proj(u)                # (B, L, nheads * d_v)
        z = self.g_proj(u)                # (B, L, d_inner)  — gate

        beta_raw = self.b_proj(u)         # (B, L, nheads)
        gk_raw = self.a_proj(u)           # (B, L, nheads)

        # Short convolutions (causal)
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        q = self.act(self.q_conv1d(q_t)[:, :, :L]).transpose(1, 2)
        k = self.act(self.k_conv1d(k_t)[:, :, :L]).transpose(1, 2)
        v = self.act(self.v_conv1d(v_t)[:, :, :L]).transpose(1, 2)

        # Update conv cache
        if cache is not None:
            qk_dim = self.nheads * self.d_k
            v_dim = self.nheads * self.d_v
            qkv_pre = torch.cat([q_t, k_t, v_t], dim=1)  # (B, total, L)
            if L >= self.d_conv:
                cache.conv_state.copy_(qkv_pre[:, :, -self.d_conv:])
            else:
                cache.conv_state.copy_(F.pad(qkv_pre, (self.d_conv - L, 0)))

        # Reshape to heads
        q = q.view(B, L, self.nheads, self.d_k).permute(0, 2, 1, 3)  # (B, H, L, d_k)
        k = k.view(B, L, self.nheads, self.d_k).permute(0, 2, 1, 3)
        v = v.view(B, L, self.nheads, self.d_v).permute(0, 2, 1, 3)

        # L2 normalize q, k
        q = l2_normalize(q, dim=-1)
        k = l2_normalize(k, dim=-1)

        # Gates
        beta = torch.sigmoid(beta_raw).permute(0, 2, 1)       # (B, H, L)
        gk = (F.logsigmoid(gk_raw)
              / self.gate_logit_normalizer).permute(0, 2, 1)   # (B, H, L), negative

        # Scan
        init = (cache.ssm_state
                if (cache is not None and cache.ssm_state.abs().sum() > 0)
                else None)
        y_heads, h_final = gated_delta_rule_scan_chunked(
            q, k, v, beta, gk,
            chunk_size=self.chunk_size, initial_state=init,
            return_final_state=(cache is not None),
        )
        if cache is not None and h_final is not None:
            cache.ssm_state.copy_(h_final)

        # (B, nheads, L, d_v) → (B, L, d_inner)
        y = y_heads.permute(0, 2, 1, 3).reshape(B, L, self.d_inner)

        # Gated norm + output
        y = self.norm(y, z)
        return self.out_proj(y)

    # ---- single-token step -----------------------------------------------

    def step(self, u_t: torch.Tensor,
             cache: MambaLayerCache) -> torch.Tensor:
        squeeze = u_t.dim() == 2
        if not squeeze:
            u_t = u_t.squeeze(1)

        Bs = u_t.shape[0]

        # Projections
        q = self.q_proj(u_t)       # (B, nheads * d_k)
        k = self.k_proj(u_t)
        v = self.v_proj(u_t)       # (B, nheads * d_v)
        z = self.g_proj(u_t)       # (B, d_inner)

        beta_raw = self.b_proj(u_t)  # (B, nheads)
        gk_raw = self.a_proj(u_t)    # (B, nheads)

        # Conv step
        qk_dim = self.nheads * self.d_k
        v_dim = self.nheads * self.d_v
        xBC = torch.cat([q, k, v], dim=-1)  # (B, total)
        cache.conv_state.copy_(torch.roll(cache.conv_state, -1, dims=-1))
        cache.conv_state[:, :, -1] = xBC

        # Apply conv weights
        q_conv_w = self.q_conv1d.weight.squeeze(1)  # (qk_dim, d_conv)
        k_conv_w = self.k_conv1d.weight.squeeze(1)
        v_conv_w = self.v_conv1d.weight.squeeze(1)

        q_state = cache.conv_state[:, :qk_dim]
        k_state = cache.conv_state[:, qk_dim:2*qk_dim]
        v_state = cache.conv_state[:, 2*qk_dim:]

        q = self.act((q_state * q_conv_w).sum(dim=-1))
        k = self.act((k_state * k_conv_w).sum(dim=-1))
        v = self.act((v_state * v_conv_w).sum(dim=-1))

        # Reshape to heads
        q = q.view(Bs, self.nheads, self.d_k)
        k = k.view(Bs, self.nheads, self.d_k)
        v = v.view(Bs, self.nheads, self.d_v)

        # L2 normalize
        q = l2_normalize(q, dim=-1)
        k = l2_normalize(k, dim=-1)

        # Gates
        beta = torch.sigmoid(beta_raw)                               # (B, H)
        gk = F.logsigmoid(gk_raw) / self.gate_logit_normalizer       # (B, H)

        # Single step
        y_h = gated_delta_rule_scan_step(
            q, k, v, beta, gk, cache.ssm_state,
        )

        y = y_h.reshape(Bs, self.d_inner)
        y = self.norm(y, z)
        y = self.out_proj(y)
        return y if squeeze else y.unsqueeze(1)


# =========================================================================
# Residual wrapper + Full model
# =========================================================================

class GatedDeltaNetResidualBlock(nn.Module):
    def __init__(self, d_model, d_k=64, d_v=128, nheads=4,
                 d_conv=4, dropout=0.1, chunk_size=64,
                 gate_logit_normalizer=8.0):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.gdn = GatedDeltaNetBlock(
            d_model, d_k=d_k, d_v=d_v, nheads=nheads,
            d_conv=d_conv, chunk_size=chunk_size,
            gate_logit_normalizer=gate_logit_normalizer,
        )
        self.dropout = nn.Dropout(dropout)

    def allocate_inference_cache(self, batch_size, device, dtype=torch.float32):
        return self.gdn.allocate_inference_cache(batch_size, device, dtype)

    def forward(self, x, cache=None):
        return x + self.dropout(self.gdn(self.norm(x), cache=cache))

    def step(self, x_t, cache):
        if x_t.dim() == 3:
            return x_t + self.gdn.step(self.norm(x_t), cache)
        return x_t + self.gdn.step(
            self.norm(x_t.unsqueeze(1)).squeeze(1), cache)


class GatedDeltaNetModel(nn.Module):
    """
    Multi-layer Gated DeltaNet model (SISO mode) with inference cache.

    Follows the same API as Mamba2Model / Mamba3Model for drop-in comparison.
    """
    def __init__(self, d_model=64, n_layers=4, d_k=64, d_v=128,
                 nheads=4, d_conv=4, dropout=0.1, chunk_size=64,
                 gate_logit_normalizer=8.0):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        self.layers = nn.ModuleList([
            GatedDeltaNetResidualBlock(
                d_model, d_k=d_k, d_v=d_v, nheads=nheads,
                d_conv=d_conv, dropout=dropout, chunk_size=chunk_size,
                gate_logit_normalizer=gate_logit_normalizer,
            )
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


def create_gated_deltanet_model(
    d_model=64, n_layers=4, d_k=64, d_v=128, nheads=4,
    d_conv=4, dropout=0.1, chunk_size=64, **kwargs,
):
    """Factory function matching baseline API pattern."""
    return GatedDeltaNetModel(
        d_model=d_model, n_layers=n_layers, d_k=d_k, d_v=d_v,
        nheads=nheads, d_conv=d_conv, dropout=dropout,
        chunk_size=chunk_size,
    )


# =========================================================================
# Smoke test
# =========================================================================

if __name__ == '__main__':
    import time as _time
    print("=" * 70)
    print("Gated DeltaNet (SISO) Pure PyTorch Baseline Test")
    print("=" * 70)

    B, L, D = 8, 64, 64
    d_k, d_v = 16, 32
    nheads, n_layers = 4, 4
    print(f"\nConfig: B={B}, L={L}, D={D}, d_k={d_k}, d_v={d_v}, "
          f"nheads={nheads}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = create_gated_deltanet_model(
        d_model=D, n_layers=n_layers, d_k=d_k, d_v=d_v,
        nheads=nheads, chunk_size=16,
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
        assert diff < 1e-3, f"Mismatch: {diff}"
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
