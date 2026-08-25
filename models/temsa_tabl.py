from __future__ import annotations

from typing import Callable, Iterable

import torch
import torch.nn as nn

from .masks import TemporalMaskGenerator


class TEMSA_TABL(nn.Module):
    """
    TEMSA with a shared CTABL backbone.

    Input:
        [B, T, D] = [B, 15, 144]

    For each temporal depth a:

        X^[a] = X ⊙ M_a
        X^(a) = X^[a] ⊙ W_a
        Z_a   = f_base(X^(a))

    where f_base is a shared CTABL backbone.

    The branch outputs are then aggregated element-wise:

        Z = sum_a Z_a

    followed by:

        squeeze -> dropout -> logits

    The temporal masks are fixed and the temporal weights W_a
    are learnable.
    """

    def __init__(
        self,
        backbone_factory: Callable[[], nn.Module],
        input_dim: int = 144,
        window: int = 15,
        depths: Iterable[int] = (3, 5, 10, 15),
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.window = int(window)
        self.num_classes = int(num_classes)

        depths = tuple(
            sorted(
                {int(d) for d in depths}
            )
        )

        if not depths:
            raise ValueError(
                "depths must not be empty."
            )

        if any(
            d <= 0 or d > self.window
            for d in depths
        ):
            raise ValueError(
                f"depths must satisfy "
                f"1 <= depth <= {self.window}."
            )

        # Full temporal window must always be present.
        if depths[-1] != self.window:
            depths = depths + (
                self.window,
            )

        self.depths = depths

        # --------------------------------------------------------------
        # Fixed temporal masks.
        #
        # T = 15:
        #
        # depth=3  -> 000000000000111
        # depth=5  -> 000000000011111
        # depth=10 -> 000001111111111
        # depth=15 -> 111111111111111
        # --------------------------------------------------------------

        self.mask_generator = TemporalMaskGenerator(
            window_size=self.window,
            depths=self.depths,
            feature_dim=self.input_dim,
        )

        # --------------------------------------------------------------
        # Learnable temporal weights.
        #
        # Initialization:
        #
        #     w_a = a / sum_j(a_j)
        #
        # Each W_a has shape [T, D].
        # --------------------------------------------------------------

        total_depth = float(
            sum(self.depths)
        )

        self.temporal_weights = (
            nn.ParameterDict()
        )

        for depth in self.depths:

            initial_value = (
                float(depth)
                / total_depth
            )

            weight = torch.full(
                (
                    self.window,
                    self.input_dim,
                ),
                initial_value,
                dtype=torch.float32,
            )

            self.temporal_weights[
                str(depth)
            ] = nn.Parameter(
                weight
            )

        # --------------------------------------------------------------
        # Shared CTABL backbone.
        # --------------------------------------------------------------

        self.backbone = backbone_factory()

        # --------------------------------------------------------------
        # TEMSA-level dropout.
        #
        # Unlike the internal CTABL dropout, this dropout is applied
        # AFTER branch aggregation.
        # --------------------------------------------------------------

        self.dropout = nn.Dropout(
            p=float(dropout)
        )

    def get_temporal_weight(
        self,
        depth: int,
    ) -> nn.Parameter:

        depth = int(depth)

        if depth not in self.depths:
            raise KeyError(
                f"Unknown depth={depth}. "
                f"Available: {self.depths}"
            )

        return self.temporal_weights[
            str(depth)
        ]

    def build_branch_input(
        self,
        x: torch.Tensor,
        depth: int,
    ) -> torch.Tensor:

        # --------------------------------------------------------------
        # Fixed temporal mask
        #
        # X^[a] = X ⊙ M_a
        # --------------------------------------------------------------

        mask = self.mask_generator.get_mask(
            depth
        )

        x_masked = (
            x
            * mask.unsqueeze(0)
        )

        # --------------------------------------------------------------
        # Learnable temporal weighting
        #
        # X^(a) = X^[a] ⊙ W_a
        # --------------------------------------------------------------

        weight = self.get_temporal_weight(
            depth
        )

        x_weighted = (
            x_masked
            * weight.unsqueeze(0)
        )

        return x_weighted

    def forward(
        self,
        x: torch.Tensor,
        return_branch_features: bool = False,
    ):

        if x.ndim != 3:
            raise ValueError(
                f"Expected input [B, T, D], "
                f"got {tuple(x.shape)}."
            )

        batch_size, time_steps, feature_dim = (
            x.shape
        )

        if time_steps != self.window:
            raise ValueError(
                f"Expected T={self.window}, "
                f"got T={time_steps}."
            )

        if feature_dim != self.input_dim:
            raise ValueError(
                f"Expected D={self.input_dim}, "
                f"got D={feature_dim}."
            )

        # --------------------------------------------------------------
        # IMPORTANT:
        #
        # The CTABL backbone is shared by all temporal branches.
        #
        # Apply the original repository-style max-norm constraint
        # exactly ONCE before entering the shared branch loop.
        # --------------------------------------------------------------

        if hasattr(
            self.backbone,
            "apply_weight_constraints",
        ):

            self.backbone.apply_weight_constraints()

        branch_features = {}

        # --------------------------------------------------------------
        # Shared-backbone temporal branches.
        # --------------------------------------------------------------

        for depth in self.depths:

            branch_input = (
                self.build_branch_input(
                    x,
                    depth,
                )
            )

            z = self.backbone(
                branch_input
            )

            if z.ndim != 3:
                raise ValueError(
                    "CTABL backbone must return "
                    f"[B, C, T], "
                    f"got {tuple(z.shape)}."
                )

            if z.shape[0] != batch_size:
                raise ValueError(
                    "Backbone changed "
                    "batch dimension."
                )

            if z.shape[1] != self.num_classes:
                raise ValueError(
                    f"Expected feature dimension "
                    f"{self.num_classes}, "
                    f"got {z.shape[1]}."
                )

            if z.shape[2] != 1:
                raise ValueError(
                    "Expected CTABL output "
                    "temporal dimension 1, "
                    f"got {z.shape[2]}."
                )

            branch_features[depth] = z

        # --------------------------------------------------------------
        # Element-wise aggregation.
        # --------------------------------------------------------------

        aggregated = torch.stack(
            [
                branch_features[d]
                for d in self.depths
            ],
            dim=0,
        ).sum(dim=0)

        # --------------------------------------------------------------
        # TEMSA dropout.
        # --------------------------------------------------------------

        aggregated = self.dropout(
            aggregated
        )

        # --------------------------------------------------------------
        # [B, 3, 1] -> [B, 3]
        # --------------------------------------------------------------

        logits = aggregated.squeeze(
            -1
        )

        if return_branch_features:

            return (
                logits,
                branch_features,
            )

        return logits

    def temporal_weight_statistics(self):

        stats = {}

        for depth in self.depths:

            weight = (
                self.get_temporal_weight(
                    depth
                ).detach()
            )

            stats[depth] = {
                "mean": weight.mean().item(),
                "std": weight.std().item(),
                "min": weight.min().item(),
                "max": weight.max().item(),
                "requires_grad": (
                    self.get_temporal_weight(
                        depth
                    ).requires_grad
                ),
            }

        return stats

    def num_trainable_parameters(self) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )