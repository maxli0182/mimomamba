"""Inference cache (conv state + recurrent state) for MIMOMamba.

Follows the usual incremental-decoding convention for recurrent SSMs:
one ``MambaLayerCache`` per block, one ``MambaInferenceCache`` per model.

    cache = model.allocate_inference_cache(batch_size, device=device)
    out = model.forward(prompt, cache=cache)     # prefill
    out = model.step(next_token, cache=cache)    # decode, one token
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class MambaLayerCache:
    conv_state: torch.Tensor  # (B, d_inner, d_conv)
    ssm_state: torch.Tensor   # (B, H, D)

    def reset(self) -> None:
        self.conv_state.zero_()
        self.ssm_state.zero_()


@dataclass
class MambaInferenceCache:
    layer_caches: List[MambaLayerCache] = field(default_factory=list)
    seqlen_offset: int = 0

    def reset(self) -> None:
        for layer_cache in self.layer_caches:
            layer_cache.reset()
        self.seqlen_offset = 0

    @property
    def is_prefilled(self) -> bool:
        return self.seqlen_offset > 0
