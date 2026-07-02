"""Lightweight A0-only models for phase5 experiments."""

from __future__ import annotations

import torch
from torch import nn


class M2A0CNNEmbeddings(nn.Module):
    """Small CNN with direction embeddings for A0-only [B, C, D, F] inputs."""

    def __init__(self, input_channels: int, direction_count: int = 7, frequency_count: int = 200, output_dim: int = 9, d_model: int = 64):
        super().__init__()
        self.direction_count = int(direction_count)
        self.frequency_count = int(frequency_count)
        self.curve = nn.Sequential(
            nn.Conv1d(int(input_channels), 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, int(d_model), kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(32),
        )
        self.direction_embedding = nn.Embedding(self.direction_count, int(d_model))
        self.head = nn.Sequential(nn.LayerNorm(int(d_model) * 32), nn.Linear(int(d_model) * 32, 128), nn.GELU(), nn.Linear(128, int(output_dim)))

    def forward(self, x: torch.Tensor, fourier: torch.Tensor | None = None) -> torch.Tensor:
        b, c, d, f = x.shape
        y = x.permute(0, 2, 1, 3).reshape(b * d, c, f)
        tokens = self.curve(y).reshape(b, d, -1, 32)
        emb = self.direction_embedding(torch.arange(d, device=x.device)).view(1, d, -1, 1)
        tokens = tokens + emb
        pooled = torch.mean(tokens, dim=1).reshape(b, -1)
        return self.head(pooled)


class A0PolarFourierNet(nn.Module):
    """A compact model that combines A0 curve CNN features and angular Fourier descriptors."""

    def __init__(self, input_channels: int, direction_count: int = 7, frequency_count: int = 200, output_dim: int = 9, d_model: int = 64):
        super().__init__()
        self.curve = nn.Sequential(
            nn.Conv2d(int(input_channels), 32, kernel_size=(3, 7), padding=(1, 3)),
            nn.GELU(),
            nn.Conv2d(32, int(d_model), kernel_size=(3, 5), padding=(1, 2)),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((int(direction_count), 32)),
        )
        self.fourier = nn.Sequential(
            nn.Conv1d(5, 32, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(32, int(d_model), kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),
        )
        hidden = int(d_model) * (int(direction_count) * 32 + 16)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, int(output_dim)))

    def forward(self, x: torch.Tensor, fourier: torch.Tensor | None = None) -> torch.Tensor:
        b = x.shape[0]
        curve = self.curve(x.float()).reshape(b, -1)
        if fourier is None:
            fourier = torch.zeros(b, x.shape[-1], 5, dtype=x.dtype, device=x.device)
        f = fourier.float().transpose(1, 2)
        fvec = self.fourier(f).reshape(b, -1)
        return self.head(torch.cat([curve, fvec], dim=1))


def create_phase5_model(model_name: str, input_channels: int, output_dim: int, direction_count: int = 7, frequency_count: int = 200, d_model: int = 64) -> nn.Module:
    name = str(model_name)
    if name in {"M2_A0_CNN_embeddings", "M2A0CNNEmbeddings"}:
        return M2A0CNNEmbeddings(input_channels, direction_count, frequency_count, output_dim, d_model)
    if name == "A0PolarFourierNet":
        return A0PolarFourierNet(input_channels, direction_count, frequency_count, output_dim, d_model)
    raise KeyError(f"Unknown phase5 A0 model: {model_name}")
