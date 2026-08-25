from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class TEMSA_BoF(nn.Module):
    """
    TEMSA-BoF.

    Shared BoF backbone with temporal multi-depth masking.

    Input:
        [B, T, D]

    For each temporal depth d:
        - keep the last d temporal positions
        - mask the earlier positions
        - pass the masked sequence through the shared BoF backbone

    Each branch produces:
        [B, num_classes]

    The branch outputs are combined using learnable temporal weights.

    The temporal weights are initialized according to:

        w_d = d / sum_j d_j

    This follows the temporal-weight formulation used by the
    existing TEMSA implementations.
    """

    def __init__(
        self,
        backbone_factory,
        input_dim: int,
        window: int,
        depths,
        num_classes: int,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.window = int(window)
        self.depths = tuple(int(d) for d in depths)
        self.num_classes = int(num_classes)

        if len(self.depths) == 0:
            raise ValueError(
                "TEMSA-BoF requires at least one temporal depth."
            )

        if any(
            depth <= 0 or depth > self.window
            for depth in self.depths
        ):
            raise ValueError(
                f"All depths must satisfy "
                f"1 <= depth <= window ({self.window})."
            )

        # ---------------------------------------------------------
        # Shared BoF backbone
        # ---------------------------------------------------------

        self.backbone = backbone_factory()

        # ---------------------------------------------------------
        # Learnable temporal weights
        #
        # One scalar weight per temporal depth.
        # ---------------------------------------------------------

        total_depth = float(
            sum(self.depths)
        )

        self.temporal_weights = nn.ParameterDict()

        for depth in self.depths:

            initial_weight = (
                float(depth) / total_depth
            )

            self.temporal_weights[str(depth)] = nn.Parameter(
                torch.tensor(
                    initial_weight,
                    dtype=torch.float32,
                )
            )

        # ---------------------------------------------------------
        # Fixed temporal masks
        #
        # Each mask keeps the LAST `depth` positions.
        #
        # Example, window=15:
        #
        # depth=3:
        #   000000000000111
        #
        # depth=5:
        #   000000000011111
        #
        # depth=10:
        #   000001111111111
        #
        # depth=15:
        #   111111111111111
        # ---------------------------------------------------------

        masks = {}

        for depth in self.depths:

            mask = torch.zeros(
                self.window,
                self.input_dim,
                dtype=torch.float32,
            )

            mask[
                self.window - depth:
            :] = 1.0

            masks[str(depth)] = mask

        self.register_buffer(
            "_temporal_masks",
            torch.stack(
                [
                    masks[str(depth)]
                    for depth in self.depths
                ],
                dim=0,
            ),
        )

    # =============================================================
    # Temporal mask
    # =============================================================

    def get_temporal_mask(
        self,
        depth: int,
    ) -> torch.Tensor:

        if depth not in self.depths:
            raise KeyError(
                f"Unknown depth={depth}. "
                f"Available depths={self.depths}."
            )

        index = self.depths.index(depth)

        return self._temporal_masks[index]

    # =============================================================
    # Temporal weight
    # =============================================================

    def get_temporal_weight(
        self,
        depth: int,
    ) -> torch.Tensor:

        if depth not in self.depths:
            raise KeyError(
                f"Unknown depth={depth}. "
                f"Available depths={self.depths}."
            )

        return self.temporal_weights[
            str(depth)
        ]

    # =============================================================
    # Forward
    # =============================================================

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

        if x.shape[1] != self.window:
            raise ValueError(
                f"Expected T={self.window}, "
                f"got T={x.shape[1]}."
            )

        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected D={self.input_dim}, "
                f"got D={x.shape[2]}."
            )

        # ---------------------------------------------------------
        # Branch outputs
        # ---------------------------------------------------------

        branches: Dict[int, torch.Tensor] = {}

        for depth in self.depths:

            mask = self.get_temporal_mask(
                depth
            )

            # [T, D] -> [B, T, D]
            mask = mask.unsqueeze(0)

            masked_x = x * mask

            branch_output = self.backbone(
                masked_x
            )

            branches[depth] = branch_output

        # ---------------------------------------------------------
        # Weighted branch aggregation
        # ---------------------------------------------------------

        weighted_sum = None

        for depth in self.depths:

            weight = self.get_temporal_weight(
                depth
            )

            branch_output = branches[depth]

            weighted_output = (
                weight * branch_output
            )

            if weighted_sum is None:
                weighted_sum = weighted_output
            else:
                weighted_sum = (
                    weighted_sum
                    + weighted_output
                )

        logits = weighted_sum

        if return_branch_features:
            return logits, branches

        return logits

    # =============================================================
    # Trainable parameter count
    # =============================================================

    def num_trainable_parameters(
        self,
    ) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )