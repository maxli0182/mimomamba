"""Vectorized coefficient-space scan.

Same recurrence as :func:`mimomamba.scan.coeff_scan`.  Only the A term depends
on the recurrent state, so ``B_t u`` and the ``C_t h`` readout are computed for
the whole sequence in chunks; the Python loop keeps only the state update.
Floating-point reduction order differs, so results match to float noise.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..scan import STATE_CAP, transition_norm


def _powers_matvec_seq(A_powers: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """v: [B, H, L, D] -> [B, H, L, K, D]."""
    return torch.einsum("hkij,bhlj->bhlki", A_powers, v)


def _weighted(vecs: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    return (vecs * coeffs.unsqueeze(-1)).sum(-2)


def coeff_scan_vectorized(
    A_powers: torch.Tensor,
    gram: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    u: torch.Tensor,
    dt: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
    cap: float = STATE_CAP,
    chunk: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, H, L, K = alpha.shape
    D = A_powers.shape[-1]
    device, dtype = alpha.device, alpha.dtype

    bu = []
    for start in range(0, L, chunk):
        end = min(start + chunk, L)
        bu.append(_weighted(_powers_matvec_seq(A_powers, u[:, :, start:end]),
                            beta[:, :, start:end]))
    Bu = torch.cat(bu, dim=2) if len(bu) > 1 else bu[0]

    h = (h0.clone() if h0 is not None
         else torch.zeros(B, H, D, device=device, dtype=dtype))
    hs = []
    for t in range(L):
        a_t = alpha[:, :, t]
        At_h = _weighted(torch.einsum("hkij,bhj->bhki", A_powers, h), a_t)
        anorm = transition_norm(a_t, gram).unsqueeze(-1)
        h = (h + dt[:, :, t].unsqueeze(-1) * (At_h / anorm + Bu[:, :, t])).clamp(-cap, cap)
        hs.append(h)
    Hs = torch.stack(hs, dim=2)

    ys = []
    for start in range(0, L, chunk):
        end = min(start + chunk, L)
        ys.append(_weighted(_powers_matvec_seq(A_powers, Hs[:, :, start:end]),
                            gamma[:, :, start:end]))
    y = torch.cat(ys, dim=2) if len(ys) > 1 else ys[0]
    return y, h
