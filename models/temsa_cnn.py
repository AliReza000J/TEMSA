from __future__ import annotations

from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .masks import TemporalMaskGenerator


class TEMSA_CNN(nn.Module):
    """Temporal Multi-Scale Attention wrapper."""

    def __init__(
        self,
        backbone_factory: Callable[[], nn.Module],
        input_dim: int = 144,
        window: int = 15,
        depths: Iterable[int] = (3, 5, 10, 15),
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
        self.learnable_weights = bool(learnable_weights)
        self.use_aggregation_relu = bool(use_aggregation_relu)
        self.force_full_window_depth = bool(force_full_window_depth)

        depths = tuple(sorted({int(d) for d in depths}))

        if not depths:
            raise ValueError("depths must not be empty.")

        if any(d <= 0 or d > self.window for d in depths):
            raise ValueError(
                f"depths must satisfy 1 <= depth <= {self.window}."
            )

        # Algorithm 1 requires the full temporal window.
        if depths[-1] != self.window and self.force_full_window_depth:
            depths = depths + (self.window,)

        self.depths = depths

        # Fixed binary masks M_a.
        self.mask_generator = TemporalMaskGenerator(
            window_size=self.window,
            depths=self.depths,
            feature_dim=self.input_dim,
        )

        # Learnable W_a.
        #
        # Eq. (19):
        #     w_a = a / sum_j(a_j)
        #
        # Every element of W_a is initialized with w_a.
        total_depth = float(sum(self.depths))

        self.temporal_weights = nn.ParameterDict()

        for depth in self.depths:
            initial_value = depth / total_depth

            weight = torch.full(
                (self.window, self.input_dim),
                initial_value,
                dtype=torch.float32,
            )

            self.temporal_weights[str(depth)] = nn.Parameter(
                weight,
                requires_grad=self.learnable_weights,
            )

        # One shared base network for all temporal branches.
        self.backbone = backbone_factory()

        # CNN classification head.
        self.global_average_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(
            self.feature_dim,
            classifier_hidden_dim,
        )

        self.fc2 = nn.Linear(
            classifier_hidden_dim,
            self.num_classes,
        )

        self.dropout = nn.Dropout(dropout)

    def get_temporal_weight(self, depth: int) -> nn.Parameter:
        depth = int(depth)

        if depth not in self.depths:
            raise KeyError(
                f"Unknown depth={depth}. Available: {self.depths}"
            )

        return self.temporal_weights[str(depth)]

    def build_branch_input(
        self,
        x: torch.Tensor,
        depth: int,
    ) -> torch.Tensor:
        # X^[a] = X ⊙ M_a
        mask = self.mask_generator.get_mask(depth)
        x_masked = x * mask.unsqueeze(0)

        # X^(a) = X^[a] ⊙ W_a
        weight = self.get_temporal_weight(depth)
        x_weighted = x_masked * weight.unsqueeze(0)

        return x_weighted

    def forward(
        self,
        x: torch.Tensor,
        return_branch_features: bool = False,
    ):
        if x.ndim != 3:
            raise ValueError(
                f"Expected input [B, T, D], got {tuple(x.shape)}."
            )

        batch_size, time_steps, feature_dim = x.shape

        if time_steps != self.window:
            raise ValueError(
                f"Expected T={self.window}, got T={time_steps}."
            )

        if feature_dim != self.input_dim:
            raise ValueError(
                f"Expected D={self.input_dim}, got D={feature_dim}."
            )

        branch_features = {}

        # Algorithm 2: parallel temporal branches.
        for depth in self.depths:
            branch_input = self.build_branch_input(
                x,
                depth,
            )

            # Z_a = f_base(X^(a))
            z = self.backbone(branch_input)

            if z.ndim != 3:
                raise ValueError(
                    f"Backbone must return [B, C, T], got {tuple(z.shape)}."
                )

            if z.shape[0] != batch_size:
                raise ValueError("Backbone changed batch dimension.")

            if z.shape[1] != self.feature_dim:
                raise ValueError(
                    f"Expected feature_dim={self.feature_dim}, "
                    f"got {z.shape[1]}."
                )

            if z.shape[2] != self.window:
                raise ValueError(
                    f"Expected temporal feature size={self.window}, "
                    f"got {z.shape[2]}."
                )

            branch_features[depth] = z

        # Feature-level element-wise summation.
        aggregated = torch.stack(
            [branch_features[d] for d in self.depths],
            dim=0,
        ).sum(dim=0)

        # ReLU -> Dropout.
        if self.use_aggregation_relu:
            aggregated = F.relu(aggregated)

        aggregated = self.dropout(aggregated)

        # CNN baseline head: GAP -> FC(512) -> FC(3).
        pooled = self.global_average_pool(
            aggregated
        ).squeeze(-1)

        hidden = F.relu(self.fc1(pooled))
        hidden = self.dropout(hidden)

        logits = self.fc2(hidden)

        if return_branch_features:
            return logits, branch_features

        return logits

    def temporal_weight_statistics(self):
        stats = {}

        for depth in self.depths:
            weight = self.get_temporal_weight(depth).detach()

            stats[depth] = {
                "mean": weight.mean().item(),
                "std": weight.std().item(),
                "min": weight.min().item(),
                "max": weight.max().item(),
                "requires_grad": self.get_temporal_weight(depth).requires_grad,
            }

        return stats

    def num_trainable_parameters(self) -> int:
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )