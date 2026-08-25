from __future__ import annotations

import torch
import torch.nn as nn


# ============================================================
# Bilinear Layer
# ============================================================

class BLLayer(nn.Module):
    """
    Bilinear Layer.

    Original repository implementation:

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

        # --------------------------------------------------
        # Original initialization
        # --------------------------------------------------

        weight1 = torch.Tensor(
            d2,
            d1,
        )

        self.W1 = nn.Parameter(
            weight1
        )

        nn.init.kaiming_uniform_(
            self.W1,
            nonlinearity="relu",
        )

        weight2 = torch.Tensor(
            t1,
            t2,
        )

        self.W2 = nn.Parameter(
            weight2
        )

        nn.init.kaiming_uniform_(
            self.W2,
            nonlinearity="relu",
        )

        bias = torch.zeros(
            d2,
            t2,
        )

        self.B = nn.Parameter(
            bias
        )

        nn.init.constant_(
            self.B,
            0,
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

        # Exactly the original BL operation:
        #
        # W1 @ X @ W2 + B

        x = (
            self.W1
            @ x
            @ self.W2
            + self.B
        )

        x = self.activation(x)

        return x


# ============================================================
# TABL Layer
# ============================================================

class TABLLayer(nn.Module):
    """
    Temporal Attention Bilinear Layer.

    This follows the original repository implementation.

    Input:
        [B, d1, t1]

    Output:
        [B, d2, t2]

    For CTABL:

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

        # --------------------------------------------------
        # W1
        # --------------------------------------------------

        weight1 = torch.Tensor(
            d2,
            d1,
        )

        self.W1 = nn.Parameter(
            weight1
        )

        nn.init.kaiming_uniform_(
            self.W1,
            nonlinearity="relu",
        )

        # --------------------------------------------------
        # Temporal attention matrix W
        #
        # Original:
        #
        # nn.init.constant_(self.W, 1/t1)
        # --------------------------------------------------

        weight = torch.Tensor(
            t1,
            t1,
        )

        self.W = nn.Parameter(
            weight
        )

        nn.init.constant_(
            self.W,
            1.0 / float(t1),
        )

        # --------------------------------------------------
        # W2
        # --------------------------------------------------

        weight2 = torch.Tensor(
            t1,
            t2,
        )

        self.W2 = nn.Parameter(
            weight2
        )

        nn.init.kaiming_uniform_(
            self.W2,
            nonlinearity="relu",
        )

        # --------------------------------------------------
        # Bias
        # --------------------------------------------------

        bias = torch.Tensor(
            d2,
            t2,
        )

        self.B = nn.Parameter(
            bias
        )

        nn.init.constant_(
            self.B,
            0,
        )

        # --------------------------------------------------
        # Original lambda
        #
        # IMPORTANT:
        # Do NOT use sigmoid parameterization.
        # The old repository directly optimized l.
        # --------------------------------------------------

        l = torch.Tensor(1)

        self.l = nn.Parameter(
            l
        )

        nn.init.constant_(
            self.l,
            0.5,
        )

    # ------------------------------------------------------
    # Original max-norm operation
    # ------------------------------------------------------

    @staticmethod
    def max_norm_(
        w: torch.Tensor,
    ) -> None:

        with torch.no_grad():

            norm = torch.linalg.matrix_norm(
                w
            )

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
        # Original repository:
        #
        # maintain lambda in [0, 1]
        # --------------------------------------------------

        with torch.no_grad():

            if self.l[0] < 0:
                self.l.fill_(0.0)

            if self.l[0] > 1:
                self.l.fill_(1.0)

        # --------------------------------------------------
        # Original TABL max-norm stabilization
        # --------------------------------------------------

        self.max_norm_(
            self.W1
        )

        self.max_norm_(
            self.W
        )

        self.max_norm_(
            self.W2
        )

        # --------------------------------------------------
        # First-mode projection
        #
        # X = W1 @ X
        # --------------------------------------------------

        x = torch.matmul(
            self.W1,
            x,
        )

        # --------------------------------------------------
        # Enforce diagonal = 1/t1
        #
        # Original repository:
        #
        # W = W - W*I + I/t1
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
        #
        # E = X @ W
        # --------------------------------------------------

        E = torch.matmul(
            x,
            W,
        )

        # --------------------------------------------------
        # Attention mask
        # --------------------------------------------------

        A = torch.softmax(
            E,
            dim=-1,
        )

        # --------------------------------------------------
        # Original soft attention
        #
        # X = l * X * A
        #     + (1-l) * X
        # --------------------------------------------------

        l = self.l[0]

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
# CTABL
# ============================================================

class CTABL(nn.Module):
    """
    CTABL baseline.

    This is a faithful reproduction of the original
    repository architecture:

        Input [B, 15, 144]
              |
           transpose
              |
        [B, 144, 15]
              |
        BL1: 144 x 15 -> 60 x 10
              |
          Dropout(0.1)
              |
        BL2: 60 x 10 -> 120 x 5
              |
          Dropout(0.1)
              |
        TABL: 120 x 5 -> 3 x 1
              |
          squeeze
              |
        logits [B, 3]

    IMPORTANT:
        The original repository applied softmax at the end.

        That softmax is intentionally NOT included here because
        the current training pipeline uses CrossEntropyLoss,
        which expects raw logits.
    """

    def __init__(
        self,
        input_dim: int = 144,
        window: int = 15,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_dim = int(
            input_dim
        )

        self.window = int(
            window
        )

        self.num_classes = int(
            num_classes
        )

        if self.input_dim != 144:
            raise ValueError(
                "The original CTABL configuration "
                "expects input_dim=144."
            )

        if self.window != 15:
            raise ValueError(
                "The original CTABL configuration "
                "expects window=15."
            )

        if self.num_classes != 3:
            raise ValueError(
                "The original CTABL configuration "
                "expects num_classes=3."
            )

        # --------------------------------------------------
        # BL1
        #
        # 144 x 15 -> 60 x 10
        # --------------------------------------------------

        self.bl1 = BLLayer(
            d1=144,
            t1=15,
            d2=60,
            t2=10,
        )

        # --------------------------------------------------
        # BL2
        #
        # 60 x 10 -> 120 x 5
        # --------------------------------------------------

        self.bl2 = BLLayer(
            d1=60,
            t1=10,
            d2=120,
            t2=5,
        )

        # --------------------------------------------------
        # TABL
        #
        # 120 x 5 -> 3 x 1
        # --------------------------------------------------

        self.tabl = TABLLayer(
            d1=120,
            t1=5,
            d2=3,
            t2=1,
        )

        # --------------------------------------------------
        # Original CTABL dropout
        # --------------------------------------------------

        self.dropout = nn.Dropout(
            p=float(dropout)
        )

    # ------------------------------------------------------
    # CTABL-level max norm
    #
    # The old repository called this immediately before
    # each layer's weights were used.
    # ------------------------------------------------------

    @staticmethod
    def max_norm_(
        w: torch.Tensor,
    ) -> None:

        with torch.no_grad():

            norm = torch.linalg.matrix_norm(
                w
            )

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

        # --------------------------------------------------
        # Original repository:
        #
        # x = x.transpose(1, 2)
        #
        # [B, T, D]
        # ->
        # [B, D, T]
        # --------------------------------------------------

        x = x.transpose(
            1,
            2,
        )

        # ==================================================
        # BL1
        # ==================================================

        self.max_norm_(
            self.bl1.W1
        )

        self.max_norm_(
            self.bl1.W2
        )

        x = self.bl1(x)

        x = self.dropout(x)

        # ==================================================
        # BL2
        # ==================================================

        self.max_norm_(
            self.bl2.W1
        )

        self.max_norm_(
            self.bl2.W2
        )

        x = self.bl2(x)

        x = self.dropout(x)

        # ==================================================
        # TABL
        # ==================================================

        self.max_norm_(
            self.tabl.W1
        )

        self.max_norm_(
            self.tabl.W
        )

        self.max_norm_(
            self.tabl.W2
        )

        x = self.tabl(x)

        # --------------------------------------------------
        # [B, 3, 1] -> [B, 3]
        #
        # Original repository used torch.squeeze(x).
        #
        # We use squeeze(-1) because it is safer for
        # batch_size=1 while producing the same shape for
        # normal batches.
        # --------------------------------------------------

        x = x.squeeze(
            -1
        )

        # --------------------------------------------------
        # IMPORTANT:
        #
        # Original:
        #
        # x = torch.softmax(x, 1)
        #
        # Current pipeline:
        #
        # CrossEntropyLoss(logits, target)
        #
        # Therefore return raw logits.
        # --------------------------------------------------

        return x

    def num_trainable_parameters(
        self,
    ) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )