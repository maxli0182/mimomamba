"""Model adapters for the SSP prediction task.

MIMOMamba is exposed twice: ``mimo_fast`` (parallel backend, the paper's
throughput-oriented implementation) and ``mimo_memory`` (coefficient-space
backend, the paper's memory-optimized implementation).  Both share the same
weights and the same recurrence.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from mimomamba import MIMOConfig, MIMOMamba
from mimomamba.baselines import (
    GatedDeltaNetModel,
    Mamba2Model,
    Mamba3Model,
    PDSSMModel,
)

MIMO_BACKENDS = {
    "mimo_fast": "parallel",
    "mimo_memory": "coeff",
}


class MIMOMambaSSP(nn.Module):
    """(B, L) sequence of profiles -> (B,) next-step profile (normalized)."""

    def __init__(self, seq_length: int = 10, d_model: int = 32, n_layers: int = 2,
                 n_heads: int = 4, d_state: int = 32, poly_degree: int = 4,
                 expand_factor: int = 1, d_conv: int = 4, dropout: float = 0.4,
                 share_A: bool = False, low_rank: int = 4, chunk_size: int = 16,
                 backend: str = "parallel", scan_backend: str = "torch"):
        super().__init__()
        self.seq_length = seq_length
        self.d_model = d_model

        self.input_embed = nn.Linear(1, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_length, d_model) * 0.02)
        self.mamba = MIMOMamba(MIMOConfig(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_state=d_state,
            poly_degree=poly_degree, expand_factor=expand_factor, d_conv=d_conv,
            dropout=dropout, share_A=share_A, low_rank=low_rank,
            chunk_size=chunk_size, backend=backend,
            scan_backend=scan_backend,
        ))
        self.output_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self._init_adapter_weights()

    def _init_adapter_weights(self) -> None:
        # The SSM owns its own initialization; only touch adapter layers.
        nn.init.xavier_uniform_(self.input_embed.weight, gain=0.5)
        if self.input_embed.bias is not None:
            nn.init.zeros_(self.input_embed.bias)
        for module in self.output_proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_embed(x.unsqueeze(-1)) + self.pos_encoding[:, :x.size(1), :]
        x = self.mamba(x)
        return self.output_proj(x[:, -1, :]).squeeze(-1)

    def enable_cuda_graphs(self, batch_size: int, seq_len: int,
                           max_len: int = 512) -> list:
        return self.mamba.enable_cuda_graphs(batch_size, seq_len, max_len=max_len)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMModel(nn.Module):
    """Hierarchical LSTM baseline (paper Appendix G.3: 2 layers, hidden 64)."""

    def __init__(self, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers,
                            dropout=dropout if num_layers > 1 else 0,
                            batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.fc(out[:, -1, :]).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransformerModel(nn.Module):
    """Transformer encoder baseline (paper: 2 layers, 4 heads, d_model 64, FFN 256)."""

    def __init__(self, d_model: int = 64, nhead: int = 4, num_layers: int = 2,
                 seq_length: int = 10, dropout: float = 0.1):
        super().__init__()
        self.input_embed = nn.Linear(1, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_length, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4,
                                           dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_embed(x.unsqueeze(-1)) + self.pos_encoding[:, :x.size(1), :]
        return self.fc(self.enc(x)[:, -1, :]).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class _BaselineAdapter(nn.Module):
    """Shared embed -> backbone -> last-step head wrapper for SSM baselines."""

    def __init__(self, seq_length: int, d_model: int, dropout: float, backbone: nn.Module):
        super().__init__()
        self.input_embed = nn.Linear(1, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_length, d_model) * 0.02)
        self.backbone = backbone
        self.output_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.input_embed.weight, gain=0.5)
        if self.input_embed.bias is not None:
            nn.init.zeros_(self.input_embed.bias)
        for module in self.output_proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_embed(x.unsqueeze(-1)) + self.pos_encoding[:, :x.size(1), :]
        x = self.backbone(x)
        return self.output_proj(x[:, -1, :]).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_ssp_model(name: str, seq_length: int, cfg: dict) -> nn.Module:
    """Create an SSP model by name. ``cfg`` is the task config dict."""
    d_model = cfg["d_model"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    d_state = cfg["d_state"]
    poly_degree = cfg["poly_degree"]
    expand = cfg["expand_factor"]
    dropout = cfg["dropout"]
    chunk_size = cfg.get("chunk_size", 16)
    share_A = cfg.get("share_A", False)
    low_rank = cfg.get("low_rank", 4)

    if name in MIMO_BACKENDS:
        return MIMOMambaSSP(
            seq_length=seq_length, d_model=d_model, n_layers=n_layers,
            n_heads=n_heads, d_state=d_state, poly_degree=poly_degree,
            expand_factor=expand, dropout=dropout, share_A=share_A,
            low_rank=low_rank, chunk_size=chunk_size,
            backend=MIMO_BACKENDS[name],
            scan_backend=cfg.get("scan_backend", "torch"),
        )
    if name == "lstm":
        return LSTMModel(hidden_size=64, num_layers=2)
    if name == "transformer":
        return TransformerModel(d_model=64, nhead=4, num_layers=2, seq_length=seq_length)

    headdim = min(16, expand * d_model)
    if name == "mamba2":
        backbone = Mamba2Model(
            d_model=d_model, n_layers=n_layers, d_state=d_state,
            d_conv=4, expand=expand, headdim=headdim, ngroups=1,
            dropout=dropout, chunk_size=chunk_size)
        return _BaselineAdapter(seq_length, d_model, dropout, backbone)
    if name == "mamba3":
        backbone = Mamba3Model(
            d_model=d_model, n_layers=n_layers, d_state=d_state,
            expand=expand, headdim=headdim, ngroups=1,
            rope_fraction=0.5, dropout=dropout, chunk_size=chunk_size)
        return _BaselineAdapter(seq_length, d_model, dropout, backbone)
    if name == "gated_deltanet":
        backbone = GatedDeltaNetModel(
            d_model=d_model, n_layers=n_layers,
            d_k=max(d_model // n_heads, 8), d_v=max(d_model // n_heads, 8),
            nheads=n_heads, d_conv=4, dropout=dropout, chunk_size=chunk_size)
        return _BaselineAdapter(seq_length, d_model, dropout, backbone)
    if name == "pdssm":
        backbone = PDSSMModel(
            d_model=d_model, n_layers=n_layers, d_state=d_state,
            K=6, tau=1.0, dropout=dropout, chunk_size=chunk_size)
        return _BaselineAdapter(seq_length, d_model, dropout, backbone)

    raise ValueError(f"unknown model {name!r}")


SSP_MODELS = ["mimo_fast", "mimo_memory", "lstm", "transformer",
              "mamba2", "mamba3", "gated_deltanet", "pdssm"]
