from __future__ import annotations

import torch
import torch.nn as nn


class LSTMBackbone(nn.Module):
    """LSTM feature extractor used as TEMSA's shared base model."""

    def __init__(
        self,
        input_dim: int = 144,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.5,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")

        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        if x.ndim != 3:
            raise ValueError(
                f"Expected [B, T, D], got {tuple(x.shape)}."
            )

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, "
                f"got {x.shape[-1]}."
            )

        # [B, T, D] -> [B, T, H]
        output, _ = self.lstm(x)

        # TEMSA expects [B, C, T]
        output = output.transpose(1, 2)

        return output

    @property
    def output_dim(self) -> int:
        return self.hidden_size