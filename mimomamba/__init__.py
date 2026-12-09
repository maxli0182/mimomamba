"""MIMOMamba: matrix-polynomial MIMO state-space model.

Paper: "MIMOMamba: From Scalar Duality to Matrix-Valued Attention",
ICML 2026 (PMLR 306).
"""

from .base import StructuredLowRankBase
from .cache import MambaInferenceCache, MambaLayerCache
from .model import (
    BACKENDS,
    MIMOConfig,
    MIMOMamba,
    MIMOMambaBlock,
    MIMOMambaSSM,
    create_mimomamba,
)
from .scan import base_powers, coeff_scan, coeff_step, power_gram

__all__ = [
    "BACKENDS",
    "MIMOConfig",
    "MIMOMamba",
    "MIMOMambaBlock",
    "MIMOMambaSSM",
    "MambaInferenceCache",
    "MambaLayerCache",
    "StructuredLowRankBase",
    "base_powers",
    "coeff_scan",
    "coeff_step",
    "create_mimomamba",
    "power_gram",
]
