"""Classification adapters for the SCP1 benchmark."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from mimomamba import MIMOConfig, MIMOMamba


class _TimeChannelMixin:
    use_time_channel: bool

    def _maybe_add_time(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_time_channel:
            return x
        t = torch.linspace(0, 1, x.size(1), device=x.device, dtype=x.dtype)
        return torch.cat([x, t.view(1, -1, 1).expand(x.size(0), -1, -1)], dim=-1)


class MIMOMambaClassifier(_TimeChannelMixin, nn.Module):
    """(B, L, C) -> (B, n_classes); the backbone is the paper's MIMOMamba."""

    def __init__(self, n_channels: int, n_classes: int, d_model: int = 64,
                 n_layers: int = 2, n_heads: int = 4, d_state: int = 64,
                 poly_degree: int = 4, expand_factor: int = 1, d_conv: int = 4,
                 dropout: float = 0.3, share_A: bool = False, low_rank: int = 4,
                 chunk_size: int = 64, backend: str = "parallel",
                 scan_backend: str = "torch", use_time_channel: bool = True):
        super().__init__()
        self.use_time_channel = use_time_channel
        input_dim = n_channels + int(use_time_channel)

        self.input_embed = nn.Linear(input_dim, d_model)
        self.mamba = MIMOMamba(MIMOConfig(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_state=d_state,
            poly_degree=poly_degree, expand_factor=expand_factor, d_conv=d_conv,
            dropout=dropout, share_A=share_A, low_rank=low_rank,
            chunk_size=chunk_size, backend=backend,
            scan_backend=scan_backend,
        ))
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )
        self._init_adapter_weights()

    def _init_adapter_weights(self) -> None:
        nn.init.xavier_uniform_(self.input_embed.weight, gain=0.5)
        if self.input_embed.bias is not None:
            nn.init.zeros_(self.input_embed.bias)
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._maybe_add_time(x)
        x = self.mamba(self.input_embed(x))
        return self.classifier(x.mean(dim=1))

    def enable_cuda_graphs(self, batch_size: int, seq_len: int,
                           max_len: int = 512) -> list:
        return self.mamba.enable_cuda_graphs(batch_size, seq_len, max_len=max_len)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMClassifier(_TimeChannelMixin, nn.Module):
    def __init__(self, n_channels: int, n_classes: int, hidden_size: int = 128,
                 num_layers: int = 2, dropout: float = 0.1,
                 use_time_channel: bool = True):
        super().__init__()
        self.use_time_channel = use_time_channel
        input_dim = n_channels + int(use_time_channel)
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers,
                            dropout=dropout if num_layers > 1 else 0,
                            batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self._maybe_add_time(x))
        return self.classifier(out.mean(dim=1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransformerClassifier(_TimeChannelMixin, nn.Module):
    def __init__(self, n_channels: int, n_classes: int, d_model: int = 128,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1,
                 max_len: int = 20000, use_time_channel: bool = True):
        super().__init__()
        self.use_time_channel = use_time_channel
        input_dim = n_channels + int(use_time_channel)
        self.input_embed = nn.Linear(input_dim, d_model)
        self.register_buffer(
            "pos_encoding", self._sinusoidal(max_len, d_model), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, d_model * 4, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    @staticmethod
    def _sinusoidal(max_len: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_embed(self._maybe_add_time(x))
        x = x + self.pos_encoding[:, :x.size(1), :]
        return self.classifier(self.encoder(x).mean(dim=1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_uea_model(name: str, n_channels: int, n_classes: int, cfg: dict) -> nn.Module:
    if name in ("mimo_fast", "mimo_memory"):
        return MIMOMambaClassifier(
            n_channels, n_classes, d_model=cfg["d_model"],
            n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
            d_state=cfg["d_state"], poly_degree=cfg["poly_degree"],
            expand_factor=cfg["expand_factor"], dropout=cfg["dropout"],
            share_A=cfg["share_A"], low_rank=cfg["low_rank"],
            chunk_size=cfg["chunk_size"],
            backend="parallel" if name == "mimo_fast" else "coeff",
            scan_backend=cfg.get("scan_backend", "torch"),
            use_time_channel=cfg.get("use_time_channel", True))
    if name == "lstm":
        return LSTMClassifier(n_channels, n_classes,
                              use_time_channel=cfg.get("use_time_channel", True))
    if name == "transformer":
        return TransformerClassifier(n_channels, n_classes,
                                     use_time_channel=cfg.get("use_time_channel", True))
    raise ValueError(f"unknown model {name!r}")


UEA_MODELS = ["mimo_fast", "mimo_memory", "lstm", "transformer"]
