import torch
import torch.nn as nn


class CNNBackbone(nn.Module):
    """CNN feature extractor used as TEMSA's shared base model."""

    def __init__(
        self,
        input_dim: int = 144,
        channels: int = 256,
        kernel_size: int = 5,
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")

        self.input_dim = input_dim
        self.channels = channels
        self.kernel_size = kernel_size

        self.conv = nn.Conv1d(
            in_channels=input_dim,
            out_channels=channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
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

        # [B, T, D] -> [B, D, T]
        x = x.transpose(1, 2)

        # [B, D, T] -> [B, C, T]
        x = torch.tanh(self.conv(x))

        return x

    @property
    def output_dim(self) -> int:
        return self.channels