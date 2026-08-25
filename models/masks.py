from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


class TemporalMaskGenerator(nn.Module):
    """
    Fixed nested temporal masks used by TEMSA.

    Paper correspondence:
        Section 3.2
        Eq. (16), Eq. (17), Eq. (18)
        Algorithm 1

    Input convention in our PyTorch implementation:
        X: [B, T, D]

    Paper convention:
        X: [D, T]

    Therefore, masks are stored internally as:
        [T, D]

    For a temporal depth a:
        M_a[t, d] = 1
        iff t belongs to the last a time steps.

    Example for T=15, a=3:

        0 0 0 0 0 0 0 0 0 0 0 0 1 1 1

    The masks are FIXED and are not learnable.
    """

    def __init__(
        self,
        window_size: int = 15,
        feature_dim: int = 144,
        depths: Iterable[int] = (3, 5, 10, 15),
    ):
        super().__init__()

        self.window_size = int(window_size)
        self.feature_dim = int(feature_dim)

        depths = tuple(sorted({int(d) for d in depths}))

        if not depths:
            raise ValueError("depths must not be empty.")

        if any(d <= 0 for d in depths):
            raise ValueError(
                f"All temporal depths must be positive. Got {depths}."
            )

        if any(d > self.window_size for d in depths):
            raise ValueError(
                f"All depths must be <= window_size={self.window_size}. "
                f"Got {depths}."
            )

        # Algorithm 1 requires a_K = T.
        if depths[-1] != self.window_size:
            depths = depths + (self.window_size,)

        self.depths = depths

        # --------------------------------------------------------------
        # Generate fixed binary masks.
        #
        # M_a has shape [T, D].
        #
        # Only the last a temporal positions are active.
        # --------------------------------------------------------------

        for depth in self.depths:
            mask = torch.zeros(
                self.window_size,
                self.feature_dim,
                dtype=torch.float32,
            )

            mask[-depth:, :] = 1.0

            # Fixed tensor -> buffer, not Parameter.
            self.register_buffer(
                f"mask_{depth}",
                mask,
                persistent=True,
            )

    def get_mask(self, depth: int) -> torch.Tensor:
        """
        Return the fixed mask M_a.

        Shape:
            [T, D]
        """

        depth = int(depth)

        if depth not in self.depths:
            raise KeyError(
                f"Unknown depth={depth}. "
                f"Available depths={self.depths}."
            )

        return getattr(self, f"mask_{depth}")

    def apply(
        self,
        x: torch.Tensor,
        depth: int,
    ) -> torch.Tensor:
        """
        Apply M_a to an input tensor.

        Eq. (16)-(18):

            X^[a] = X ⊙ M_a

        Parameters
        ----------
        x:
            Tensor with shape [B, T, D].

        depth:
            Temporal depth a.

        Returns
        -------
        Tensor:
            Masked tensor with shape [B, T, D].
        """

        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape [B, T, D], "
                f"got {tuple(x.shape)}."
            )

        _, t, d = x.shape

        if t != self.window_size:
            raise ValueError(
                f"Expected T={self.window_size}, got T={t}."
            )

        if d != self.feature_dim:
            raise ValueError(
                f"Expected D={self.feature_dim}, got D={d}."
            )

        mask = self.get_mask(depth)

        return x * mask.unsqueeze(0)

    def all_masks(self) -> dict[int, torch.Tensor]:
        """Return all masks as a dictionary."""

        return {
            depth: self.get_mask(depth)
            for depth in self.depths
        }

    def extra_repr(self) -> str:
        return (
            f"window_size={self.window_size}, "
            f"feature_dim={self.feature_dim}, "
            f"depths={self.depths}"
        )