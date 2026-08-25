from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoFBackbone(nn.Module):
    """
    Convolutional Temporal Correlation BoF.

    Faithful to the reference implementation:

        ConvolutionalTemporalCorrelationBoFAdaptivePyramid

    Input:
        [B, T, D] = [B, 15, 144]

    Reference pipeline:

        Input
          ↓
        transpose
          ↓
        Conv1d(144 -> 256, kernel=5, padding=2)
          ↓
        tanh
          ↓
        Temporal BoF
          ↓
        histogram
          ↓
        Input-level BoF histogram × 0
          ↓
        concatenate
          ↓
        FC(256 * 3 + 256 -> 512)
          ↓
        ReLU
          ↓
        Dropout(p=0.5)
          ↓
        FC(512 -> 3)

    Output:
        [B, 3] logits

    IMPORTANT:
        The input-level BoF branch (bof_conv2) is intentionally
        preserved because it exists in the reference repository,
        even though its resulting histogram is multiplied by zero
        before concatenation.

        This is necessary to preserve the reference architecture
        and parameterization for a fair baseline comparison.
    """

    def __init__(
        self,
        input_dim: int = 144,
        window: int = 15,
        num_classes: int = 3,
        split_horizon: int = 5,
        n_codewords: int = 256,
        n_conv: int = 256,
        use_scaling: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.window = int(window)
        self.num_classes = int(num_classes)

        self.split_horizon = int(
            split_horizon
        )

        self.n_codewords = int(
            n_codewords
        )

        self.n_conv = int(
            n_conv
        )

        self.use_scaling = bool(
            use_scaling
        )

        if self.input_dim != 144:
            raise ValueError(
                "BoF expects input_dim=144."
            )

        if self.window != 15:
            raise ValueError(
                "BoF expects window=15."
            )

        if self.num_classes != 3:
            raise ValueError(
                "BoF expects num_classes=3."
            )

        if self.window % self.split_horizon != 0:
            raise ValueError(
                "window must be divisible by "
                "split_horizon."
            )

        self.n_levels = (
            self.window
            // self.split_horizon
        )

        # ==========================================================
        # Reference adaptive scaling parameters
        # ==========================================================

        self.a = nn.Parameter(
            torch.FloatTensor(
                data=[1.0]
            )
        )

        self.c = nn.Parameter(
            torch.FloatTensor(
                data=[0.0]
            )
        )

        self.a2 = nn.Parameter(
            torch.FloatTensor(
                data=[1.0]
            )
        )

        self.c2 = nn.Parameter(
            torch.FloatTensor(
                data=[0.0]
            )
        )

        # ==========================================================
        # Histogram scaling parameters
        # ==========================================================

        self.n1 = nn.Parameter(
            torch.FloatTensor(
                data=[
                    float(self.n_codewords)
                ]
            )
        )

        self.n2 = nn.Parameter(
            torch.FloatTensor(
                data=[
                    float(self.split_horizon)
                ]
            )
        )

        self.n12 = nn.Parameter(
            torch.FloatTensor(
                data=[
                    float(self.n_codewords)
                ]
            )
        )

        self.n22 = nn.Parameter(
            torch.FloatTensor(
                data=[
                    float(self.split_horizon)
                ]
            )
        )

        # ==========================================================
        # Dictionary
        #
        # Reference:
        #
        # Conv1d(n_conv, n_codewords, kernel_size=1)
        # ==========================================================

        self.bof_conv = nn.Conv1d(
            self.n_conv,
            self.n_codewords,
            kernel_size=1,
        )

        # ==========================================================
        # Dictionary 2
        #
        # Reference:
        #
        # Conv1d(144, n_codewords, kernel_size=1)
        #
        # This branch is retained exactly because the reference
        # forward pass constructs histogram2 and multiplies it by 0.
        # ==========================================================

        self.bof_conv2 = nn.Conv1d(
            self.input_dim,
            self.n_codewords,
            kernel_size=1,
        )

        # ==========================================================
        # Input convolution
        # ==========================================================

        self.input_conv = nn.Conv1d(
            self.input_dim,
            self.n_conv,
            kernel_size=5,
            padding=2,
        )

        # ==========================================================
        # Reference BatchNorm layer.
        #
        # NOTE:
        # The original repository defines this layer but does not
        # use it in forward().
        #
        # It is therefore intentionally kept unused.
        # ==========================================================

        self.bn_cnv = nn.BatchNorm1d(
            self.n_conv
        )

        # ==========================================================
        # Classifier
        #
        # Temporal histogram:
        #
        #     256 * 3 = 768
        #
        # Input-level histogram:
        #
        #     256
        #
        # Concatenated:
        #
        #     768 + 256 = 1024
        #
        # This exactly matches:
        #
        # nn.Linear(
        #     n_codewords * n_levels + n_codewords,
        #     512
        # )
        # ==========================================================

        self.fc1 = nn.Linear(
            self.n_codewords
            * self.n_levels
            + self.n_codewords,
            512,
        )

        self.fc2 = nn.Linear(
            512,
            self.num_classes,
        )

        # Reference uses F.dropout(p=0.5)
        # in forward().
        #
        # We keep a module here only to expose the same
        # configurable interface. The forward path uses
        # F.dropout directly to match the reference behavior.
        self.dropout = nn.Dropout(
            p=float(dropout)
        )

    # ==============================================================
    # Input-level BoF
    # ==============================================================

    def apply_temporal_bof_input(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # ----------------------------------------------------------
        # Step 1:
        # Measure similarity with each codeword.
        # ----------------------------------------------------------

        x = self.bof_conv2(x)

        # ----------------------------------------------------------
        # Step 2:
        # Adaptive scaling.
        # ----------------------------------------------------------

        if self.use_scaling:

            x = torch.tanh(
                self.a.expand_as(x)
                * x
                + self.c.expand_as(x)
            )

        else:

            x = torch.tanh(x)

        x = (
            x + 1.0
        ) / 2.0

        # ----------------------------------------------------------
        # Step 3:
        # Normalize similarity vectors over codewords.
        # ----------------------------------------------------------

        x = (
            x
            / (
                torch.sum(
                    x,
                    dim=1,
                    keepdim=True,
                )
                + 1e-8
            )
        ) * self.n12

        # ----------------------------------------------------------
        # Step 4:
        # Pool over the complete temporal window.
        #
        # Reference:
        #
        #     F.avg_pool1d(x, 15) * 15
        # ----------------------------------------------------------

        x = (
            F.avg_pool1d(
                x,
                self.window,
            )
            * self.window
        )

        # ----------------------------------------------------------
        # Flatten histogram.
        # ----------------------------------------------------------

        x = x.reshape(
            x.size(0),
            -1,
        )

        return x

    # ==============================================================
    # Temporal BoF
    # ==============================================================

    def apply_temporal_bof(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # ----------------------------------------------------------
        # Step 1:
        # Measure similarity with each codeword.
        # ----------------------------------------------------------

        x = self.bof_conv(x)

        # ----------------------------------------------------------
        # Step 2:
        # Adaptive scaling.
        # ----------------------------------------------------------

        if self.use_scaling:

            x = torch.tanh(
                self.a.expand_as(x)
                * x
                + self.c.expand_as(x)
            )

        else:

            x = torch.tanh(x)

        x = (
            x + 1.0
        ) / 2.0

        # ----------------------------------------------------------
        # Step 3:
        # Normalize similarity vectors over codewords.
        # ----------------------------------------------------------

        x = (
            x
            / (
                torch.sum(
                    x,
                    dim=1,
                    keepdim=True,
                )
                + 1e-8
            )
        ) * self.n1

        # ----------------------------------------------------------
        # Step 4:
        # Temporal pooling.
        #
        # [B, 256, 15]
        #       ↓
        # [B, 256, 3]
        # ----------------------------------------------------------

        x = (
            F.avg_pool1d(
                x,
                self.split_horizon,
            )
            * self.n2
        )

        # ----------------------------------------------------------
        # Flatten histogram.
        # ----------------------------------------------------------

        x = x.reshape(
            x.size(0),
            -1,
        )

        return x

    # ==============================================================
    # Forward
    # ==============================================================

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

        # ----------------------------------------------------------
        # [B, T, D] -> [B, D, T]
        # ----------------------------------------------------------

        x = x.transpose(
            1,
            2,
        )

        # ----------------------------------------------------------
        # Reference input-level histogram.
        #
        # IMPORTANT:
        #
        # This is intentionally calculated and then multiplied
        # by zero, exactly as in the reference implementation.
        # ----------------------------------------------------------

        histogram2 = (
            self.apply_temporal_bof_input(x)
            * 0
        )

        # ----------------------------------------------------------
        # Input convolution.
        # ----------------------------------------------------------

        x = self.input_conv(x)

        x = torch.tanh(x)

        # ----------------------------------------------------------
        # Temporal BoF.
        # ----------------------------------------------------------

        temporal_histogram = (
            self.apply_temporal_bof(x)
        )

        # ----------------------------------------------------------
        # Reference concatenation.
        #
        # temporal_histogram:
        #     [B, 768]
        #
        # histogram2:
        #     [B, 256]
        #
        # result:
        #     [B, 1024]
        # ----------------------------------------------------------

        temporal_histogram = torch.cat(
            [
                temporal_histogram,
                histogram2,
            ],
            dim=1,
        )

        # ----------------------------------------------------------
        # Classifier.
        # ----------------------------------------------------------

        x = F.relu(
            self.fc1(
                temporal_histogram
            )
        )

        # Exact reference behavior:
        x = F.dropout(
            x,
            p=0.5,
            training=self.training,
        )

        logits = self.fc2(x)

        return logits

    # ==============================================================
    # Parameter count
    # ==============================================================

    def num_trainable_parameters(
        self,
    ) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )