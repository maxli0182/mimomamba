"""Coefficient-space scan for the MIMOMamba recurrence.

The paper's update (Appendix G / Algorithm 1, Euler discretization) is

    A_t = sum_k alpha_k A^k,   B_t = sum_k beta_k A^k,   C_t = sum_k gamma_k A^k
    h_t = (I + dt_t * A_t / max(||A_t||_F, 1)) h_{t-1} + dt_t * B_t u_t
    y_t = C_t h_t

with ``h`` clamped to [-10, 10].  The Frobenius normalization of ``A_t`` is
part of the reference implementation and is kept here verbatim; because
``A_t`` stays in the polynomial ring, its norm follows from the Gram matrix of
the base powers,

    ||A_t||_F^2 = alpha^T G alpha,   G[k, l] = <A^k, A^l>_F,

so it can be evaluated without materializing any D x D time-varying matrix.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

STATE_CAP = 10.0


def base_powers(A_bases: torch.Tensor, n_coeffs: int) -> torch.Tensor:
    """[H, D, D] -> [H, K, D, D] with entries A^0 .. A^{K-1}."""
    H, D, _ = A_bases.shape
    eye = torch.eye(D, device=A_bases.device, dtype=A_bases.dtype)
    powers = [eye.unsqueeze(0).expand(H, D, D)]
    cur = A_bases
    for _ in range(1, n_coeffs):
        powers.append(cur)
        cur = cur @ A_bases
    return torch.stack(powers, dim=1)


def power_gram(A_powers: torch.Tensor) -> torch.Tensor:
    """G[b, k, l] = <A^k, A^l>_F, shape [H, K, K]."""
    return torch.einsum("hkij,hlij->hkl", A_powers, A_powers)


def _powers_matvec(A_powers: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[A^0 v, ..., A^{K-1} v] for v of shape [B, H, ...] -> [B, H, K, ...]."""
    return torch.einsum("hkij,bhj->bhki", A_powers, v)


def _weighted(vecs: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """sum_k coeffs[..., k] * vecs[..., k, :]."""
    return (vecs * coeffs.unsqueeze(-1)).sum(-2)


def transition_norm(alpha: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    """||A_t||_F from coefficients, shape [B, H] (already clamped to >= 1)."""
    quad = torch.einsum("bhp,hpq,bhq->bh", alpha, gram, alpha)
    return quad.clamp(min=1.0).sqrt()


def coeff_scan(
    A_powers: torch.Tensor,
    gram: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    u: torch.Tensor,
    dt: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
    cap: float = STATE_CAP,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference scan.

    A_powers: [H, K, D, D]; gram: [H, K, K]
    alpha/beta/gamma: [B, H, L, K]; u: [B, H, L, D]; dt: [B, H, L]
    h0: [B, H, D] or None
    Returns y: [B, H, L, D], h_last: [B, H, D]
    """
    B, H, L, _ = alpha.shape
    D = A_powers.shape[-1]

    h = (h0.clone() if h0 is not None
         else torch.zeros(B, H, D, device=alpha.device, dtype=alpha.dtype))
    ys = []

    for t in range(L):
        a_t = alpha[:, :, t]
        At_h = _weighted(_powers_matvec(A_powers, h), a_t)
        Bt_u = _weighted(_powers_matvec(A_powers, u[:, :, t]), beta[:, :, t])

        anorm = transition_norm(a_t, gram).unsqueeze(-1)
        h = h + dt[:, :, t].unsqueeze(-1) * (At_h / anorm + Bt_u)
        h = h.clamp(-cap, cap)

        ys.append(_weighted(_powers_matvec(A_powers, h), gamma[:, :, t]))

    return torch.stack(ys, dim=2), h


def coeff_step(
    A_powers: torch.Tensor,
    gram: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    u: torch.Tensor,
    dt: torch.Tensor,
    h: torch.Tensor,
    cap: float = STATE_CAP,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One step of the same recurrence (single-token inference).

    alpha/beta/gamma: [B, H, K]; u: [B, H, D]; dt: [B, H]; h: [B, H, D].
    """
    At_h = _weighted(_powers_matvec(A_powers, h), alpha)
    Bt_u = _weighted(_powers_matvec(A_powers, u), beta)

    anorm = transition_norm(alpha, gram).unsqueeze(-1)
    h_new = (h + dt.unsqueeze(-1) * (At_h / anorm + Bt_u)).clamp(-cap, cap)

    y = _weighted(_powers_matvec(A_powers, h_new), gamma)
    return y, h_new
