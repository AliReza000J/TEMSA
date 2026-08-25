from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .masks import TemporalMaskGenerator


class TEMSA_CNN_Independent(nn.Module):
    """
    TEMSA-CNN variant with independent CNN backbones.

    This model is used only for the ablation/efficiency analysis
    comparing shared versus independent backbone parameters.

    The architecture is identical to TEMSA_CNN except that each
    temporal branch has its own CNN backbone.

    Shared TEMSA-CNN:
        X^(a1) -> shared CNN
        X^(a2) -> shared CNN
        X^(a3) -> shared CNN
        X^(a4) -> shared CNN

    Independent TEMSA-CNN:
        X^(a1) -> CNN_1
        X^(a2) -> CNN_2
        X^(a3) -> CNN_3
        X^(a4) -> CNN_4
    """

    def __init__(
        self,
        backbone_factory: Callable[[], nn.Module],
        input_dim: int = 144,
        window: int = 15,
        depths=(3, 5, 10, 15),
        feature_dim: int = 256,
        num_classes: int = 3,
        dropout: float = 0.5,
        classifier_hidden_dim: int = 512,
        learnable_weights: bool = True,
        use_aggregation_relu: bool = True,
        force_full_window_depth: bool = True,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.window = int(window)
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)

        depths = tuple(
            sorted(
                {
                    int(d)
                    for d in depths
                }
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

        if (
            force_full_window_depth
            and depths[-1] != self.window
        ):
            depths = depths + (
                self.window,
            )

        self.depths = depths

        # ------------------------------------------------------
        # Fixed temporal masks
        # ------------------------------------------------------

        self.mask_generator = TemporalMaskGenerator(
            window_size=self.window,
            depths=self.depths,
            feature_dim=self.input_dim,
        )

        # ------------------------------------------------------
        # Temporal weighting matrices
        #
        # Same initialization and learnability as TEMSA-CNN.
        # ------------------------------------------------------

        total_depth = float(
            sum(self.depths)
        )

        self.temporal_weights = (
            nn.ParameterDict()
        )

        for depth in self.depths:

            initial_value = (
                depth / total_depth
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
                weight,
                requires_grad=learnable_weights,
            )

        # ------------------------------------------------------
        # Independent CNN backbones
        #
        # IMPORTANT:
        # One separately parameterized backbone per branch.
        # ------------------------------------------------------

        self.backbones = nn.ModuleDict()

        for depth in self.depths:

            self.backbones[
                str(depth)
            ] = backbone_factory()

        # ------------------------------------------------------
        # CNN classification head
        # ------------------------------------------------------

        self.global_average_pool = (
            nn.AdaptiveAvgPool1d(1)
        )

        self.fc1 = nn.Linear(
            self.feature_dim,
            classifier_hidden_dim,
        )

        self.fc2 = nn.Linear(
            classifier_hidden_dim,
            self.num_classes,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.use_aggregation_relu = bool(
            use_aggregation_relu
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

        # X^[a] = X ⊙ M_a
        mask = (
            self.mask_generator
            .get_mask(depth)
        )

        x_masked = (
            x *
            mask.unsqueeze(0)
        )

        # X^(a) = X^[a] ⊙ W_a
        weight = (
            self.get_temporal_weight(
                depth
            )
        )

        x_weighted = (
            x_masked *
            weight.unsqueeze(0)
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

        branch_features = {}

        # ------------------------------------------------------
        # Independent temporal branches
        # ------------------------------------------------------

        for depth in self.depths:

            branch_input = (
                self.build_branch_input(
                    x,
                    depth,
                )
            )

            # Each depth uses its own backbone.
            backbone = self.backbones[
                str(depth)
            ]

            z = backbone(
                branch_input
            )

            if z.ndim != 3:
                raise ValueError(
                    "Backbone must return "
                    "[B, C, T], got "
                    f"{tuple(z.shape)}."
                )

            if z.shape[0] != batch_size:
                raise ValueError(
                    "Backbone changed "
                    "batch dimension."
                )

            if z.shape[1] != self.feature_dim:
                raise ValueError(
                    f"Expected feature_dim="
                    f"{self.feature_dim}, "
                    f"got {z.shape[1]}."
                )

            if z.shape[2] != self.window:
                raise ValueError(
                    f"Expected temporal "
                    f"feature size={self.window}, "
                    f"got {z.shape[2]}."
                )

            branch_features[
                depth
            ] = z

        # ------------------------------------------------------
        # Feature-level summation
        # ------------------------------------------------------

        aggregated = torch.stack(
            [
                branch_features[d]
                for d in self.depths
            ],
            dim=0,
        ).sum(dim=0)

        # ------------------------------------------------------
        # Post-aggregation ReLU
        # ------------------------------------------------------

        if self.use_aggregation_relu:
            aggregated = F.relu(
                aggregated
            )

        # ------------------------------------------------------
        # Dropout
        # ------------------------------------------------------

        aggregated = self.dropout(
            aggregated
        )

        # ------------------------------------------------------
        # CNN head: GAP -> FC -> ReLU -> Dropout -> FC
        # ------------------------------------------------------

        pooled = (
            self.global_average_pool(
                aggregated
            ).squeeze(-1)
        )

        hidden = F.relu(
            self.fc1(pooled)
        )

        hidden = self.dropout(
            hidden
        )

        logits = self.fc2(
            hidden
        )

        if return_branch_features:
            return (
                logits,
                branch_features,
            )

        return logits

    def temporal_weight_statistics(
        self,
    ):

        stats = {}

        for depth in self.depths:

            weight = (
                self.get_temporal_weight(
                    depth
                ).detach()
            )

            stats[depth] = {
                "mean":
                    weight.mean().item(),

                "std":
                    weight.std().item(),

                "min":
                    weight.min().item(),

                "max":
                    weight.max().item(),

                "requires_grad":
                    self.get_temporal_weight(
                        depth
                    ).requires_grad,
            }

        return stats

    def num_trainable_parameters(
        self,
    ) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )