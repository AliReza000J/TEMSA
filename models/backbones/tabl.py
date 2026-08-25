from __future__ import annotations

import torch
import torch.nn as nn


# ============================================================
# Bilinear Layer
# ============================================================

class BLLayer(nn.Module):
    """
    Bilinear Layer.

    Faithful to the original repository:

        Y = ReLU(W1 X W2 + B)

    Input:
        [B, d1, t1]

    Output:
        [B, d2, t2]
    """

    def __init__(
        self,
        d1: int,
        t1: int,
        d2: int,
        t2: int,
    ):
        super().__init__()

        self.d1 = int(d1)
        self.t1 = int(t1)
        self.d2 = int(d2)
        self.t2 = int(t2)

        self.W1 = nn.Parameter(
            torch.empty(d2, d1)
        )

        self.W2 = nn.Parameter(
            torch.empty(t1, t2)
        )

        self.B = nn.Parameter(
            torch.zeros(d2, t2)
        )

        nn.init.kaiming_uniform_(
            self.W1,
            nonlinearity="relu",
        )

        nn.init.kaiming_uniform_(
            self.W2,
            nonlinearity="relu",
        )

        self.activation = nn.ReLU()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                f"Expected [B, D, T], "
                f"got {tuple(x.shape)}."
            )

        if x.shape[1] != self.d1:
            raise ValueError(
                f"Expected feature dimension "
                f"{self.d1}, got {x.shape[1]}."
            )

        if x.shape[2] != self.t1:
            raise ValueError(
                f"Expected temporal dimension "
                f"{self.t1}, got {x.shape[2]}."
            )

        x = (
            self.W1
            @ x
            @ self.W2
            + self.B
        )

        return self.activation(x)


# ============================================================
# TABL Layer
# ============================================================

class TABLLayer(nn.Module):
    """
    Temporal Attention Bilinear Layer.

    Faithful to the original repository.

    Input:
        [B, d1, t1]

    Output:
        [B, d2, t2]

    CTABL configuration:

        120 x 5 -> 3 x 1
    """

    def __init__(
        self,
        d1: int,
        t1: int,
        d2: int,
        t2: int,
    ):
        super().__init__()

        self.d1 = int(d1)
        self.t1 = int(t1)
        self.d2 = int(d2)
        self.t2 = int(t2)

        self.W1 = nn.Parameter(
            torch.empty(d2, d1)
        )

        self.W = nn.Parameter(
            torch.empty(t1, t1)
        )

        self.W2 = nn.Parameter(
            torch.empty(t1, t2)
        )

        self.B = nn.Parameter(
            torch.zeros(d2, t2)
        )

        nn.init.kaiming_uniform_(
            self.W1,
            nonlinearity="relu",
        )

        nn.init.constant_(
            self.W,
            1.0 / float(t1),
        )

        nn.init.kaiming_uniform_(
            self.W2,
            nonlinearity="relu",
        )

        nn.init.constant_(
            self.B,
            0.0,
        )

        # IMPORTANT:
        # Original repository used a direct trainable lambda.
        self.l = nn.Parameter(
            torch.tensor(0.5)
        )

    @staticmethod
    def max_norm_(
        w: torch.Tensor,
    ) -> None:

        with torch.no_grad():

            norm = torch.linalg.matrix_norm(w)

            if norm > 10.0:

                w.mul_(
                    10.0
                    / (
                        norm
                        + 1e-8
                    )
                )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                f"Expected [B, D, T], "
                f"got {tuple(x.shape)}."
            )

        if x.shape[1] != self.d1:
            raise ValueError(
                f"Expected feature dimension "
                f"{self.d1}, got {x.shape[1]}."
            )

        if x.shape[2] != self.t1:
            raise ValueError(
                f"Expected temporal dimension "
                f"{self.t1}, got {x.shape[2]}."
            )

        # --------------------------------------------------
        # Keep lambda inside [0, 1].
        #
        # This reproduces the old repository behavior.
        # --------------------------------------------------

        with torch.no_grad():

            if self.l.item() < 0:
                self.l.fill_(0.0)

            elif self.l.item() > 1:
                self.l.fill_(1.0)

        # --------------------------------------------------
        # Original max-norm stabilization.
        # --------------------------------------------------

        self.max_norm_(self.W1)
        self.max_norm_(self.W)
        self.max_norm_(self.W2)

        # --------------------------------------------------
        # First-mode projection
        # --------------------------------------------------

        x = torch.matmul(
            self.W1,
            x,
        )

        # --------------------------------------------------
        # Fixed diagonal = 1 / t1
        # --------------------------------------------------

        eye = torch.eye(
            self.t1,
            dtype=x.dtype,
            device=x.device,
        )

        W = (
            self.W
            - self.W * eye
            + eye / float(self.t1)
        )

        # --------------------------------------------------
        # Temporal attention
        # --------------------------------------------------

        E = torch.matmul(
            x,
            W,
        )

        A = torch.softmax(
            E,
            dim=-1,
        )

        # --------------------------------------------------
        # Soft attention
        # --------------------------------------------------

        l = self.l

        x = (
            l * x * A
            + (1.0 - l) * x
        )

        # --------------------------------------------------
        # Temporal mapping
        # --------------------------------------------------

        x = (
            x @ self.W2
            + self.B
        )

        return x


# ============================================================
# CTABL Backbone
# ============================================================

class CTABLBackbone(nn.Module):

    def __init__(
        self,
        input_dim: int = 144,
        window: int = 15,
        num_classes: int = 3,
        dropout: float = 0.1,
        apply_max_norm: bool = True,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.window = int(window)
        self.num_classes = int(num_classes)

        self.apply_max_norm = bool(
            apply_max_norm
        )

        if self.input_dim != 144:
            raise ValueError(
                "CTABL expects input_dim=144."
            )

        if self.window != 15:
            raise ValueError(
                "CTABL expects window=15."
            )

        if self.num_classes != 3:
            raise ValueError(
                "CTABL expects num_classes=3."
            )

        self.bl1 = BLLayer(
            d1=144,
            t1=15,
            d2=60,
            t2=10,
        )

        self.bl2 = BLLayer(
            d1=60,
            t1=10,
            d2=120,
            t2=5,
        )

        self.tabl = TABLLayer(
            d1=120,
            t1=5,
            d2=3,
            t2=1,
        )

        self.dropout = nn.Dropout(
            p=float(dropout)
        )

    @staticmethod
    def max_norm_(
        w: torch.Tensor,
    ) -> None:

        with torch.no_grad():

            norm = torch.linalg.matrix_norm(w)

            if norm > 10.0:

                w.mul_(
                    10.0
                    / (
                        norm
                        + 1e-8
                    )
                )

    def apply_weight_constraints(self):

        """
        Apply the original repository-style
        max-norm constraint exactly once.

        Important for TEMSA:
        the backbone is shared by multiple temporal
        branches, so weights must not be modified
        between branches inside the same autograd graph.
        """

        self.max_norm_(self.bl1.W1)
        self.max_norm_(self.bl1.W2)

        self.max_norm_(self.bl2.W1)
        self.max_norm_(self.bl2.W2)

        self.max_norm_(self.tabl.W1)
        self.max_norm_(self.tabl.W)
        self.max_norm_(self.tabl.W2)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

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

        # --------------------------------------------------
        # Preserve baseline behavior.
        #
        # For standalone TABL:
        # max-norm is applied exactly as before.
        #
        # For TEMSA:
        # this is disabled here and applied once by
        # TEMSA before all shared-backbone branches.
        # --------------------------------------------------

        if self.apply_max_norm:

            self.apply_weight_constraints()

        # [B, T, D] -> [B, D, T]

        x = x.transpose(
            1,
            2,
        )

        # --------------------------------------------------
        # BL1
        # --------------------------------------------------

        x = self.bl1(x)

        x = self.dropout(x)

        # --------------------------------------------------
        # BL2
        # --------------------------------------------------

        x = self.bl2(x)

        x = self.dropout(x)

        # --------------------------------------------------
        # TABL
        # --------------------------------------------------

        x = self.tabl(x)

        # [B, 3, 1]

        return x

    def num_trainable_parameters(self) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )