"""Structured low-rank base matrix used by MIMOMamba.

Every head owns one base matrix

    A_base = diag(d) + U V^T,   U, V in R^{n x r},  r = 4 by default

as described in the paper (Appendix G.3).  The time-varying transition is a
polynomial in this base, ``A_t = sum_k alpha_k A_base^k``, so A_base only has
to be non-derogatory (true almost surely for this parameterization) for the
polynomial ring to span the full commuting algebra.

The Frobenius stabilization below is the one used for every reported result:
rescale so that ``||A_base||_F / sqrt(n) = 0.95``, with the denominator
floored at 0.5 — a base whose normalized norm is below 0.5 is amplified only
mildly instead of being rescaled all the way to 0.95.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class StructuredLowRankBase(nn.Module):
    """A_base = diag(d) + U V^T with rank r."""

    def __init__(self, n: int, rank: int = 4):
        super().__init__()
        self.n = n
        self.rank = max(1, min(rank, n))

        self.diag = nn.Parameter(torch.randn(n) * 0.1)
        self.U = nn.Parameter(torch.randn(n, self.rank) * 0.1 / math.sqrt(self.rank))
        self.V = nn.Parameter(torch.randn(n, self.rank) * 0.1 / math.sqrt(self.rank))

    def forward(self) -> torch.Tensor:
        return torch.diag(self.diag) + self.U @ self.V.T

    def stabilized(self, scale: float = 0.95) -> torch.Tensor:
        A = self.forward()
        norm = torch.norm(A, p="fro") / math.sqrt(self.n)
        return A / torch.clamp(norm, min=0.5) * scale
