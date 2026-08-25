from __future__ import annotations

from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


SUPPORTED_HORIZONS = (10, 20, 30, 50, 100)


class FI2010WalkForward(Dataset):

    def __init__(
        self,
        h5_path: str,
        split: int,
        train: bool,
        window: int = 15,
        horizon: int = 10,
        normalization: Optional[str] = "std",
        epsilon: float = 1e-15,
    ):
        super().__init__()

        if not 0 <= split <= 8:
            raise ValueError("split must be in [0, 8].")

        if horizon not in SUPPORTED_HORIZONS:
            raise ValueError(
                f"horizon must be one of {SUPPORTED_HORIZONS}"
            )

        self.h5_path = h5_path
        self.split = split
        self.train = train
        self.window = int(window)
        self.horizon = int(horizon)

        with h5py.File(h5_path, "r") as f:
            features = np.asarray(
                f["features"],
                dtype=np.float32,
            )

            targets = np.asarray(
                f["targets"],
                dtype=np.int64,
            )

            train_idx = np.asarray(
                f["day_train_split_idx"],
                dtype=bool,
            )

            test_idx = np.asarray(
                f["day_test_split_idx"],
                dtype=bool,
            )

            stock_idx = np.asarray(
                f["stock_idx"],
                dtype=bool,
            )

        if features.ndim != 2:
            raise ValueError(
                f"features must be [N, D], got {features.shape}"
            )

        if features.shape[1] != 144:
            raise ValueError(
                f"Expected 144 input features, got {features.shape[1]}"
            )

        if targets.ndim != 2:
            raise ValueError(
                f"targets must be [N, 5], got {targets.shape}"
            )

        horizon_to_column = {
            10: 0,
            20: 1,
            30: 2,
            50: 3,
            100: 4,
        }

        target_column = horizon_to_column[horizon]

        if train:
            split_mask = train_idx[split]
            normalization_mask = train_idx[split]
        else:
            split_mask = test_idx[split]
            normalization_mask = train_idx[split]

        # Fold-specific normalization.
        if normalization is None:
            self.mean = None
            self.std = None

        elif normalization == "std":

            mean = features[normalization_mask].mean(axis=0)
            std = features[normalization_mask].std(axis=0)

            features = (
                features - mean
            ) / (
                std + epsilon
            )

            self.mean = mean
            self.std = std

        else:
            raise ValueError(
                "normalization must be None or 'std'."
            )

        # Keep stock boundaries intact.
        self.features_per_stock = []
        self.labels_per_stock = []

        n_stocks = stock_idx.shape[0]

        for stock in range(n_stocks):

            mask = np.logical_and(
                split_mask,
                stock_idx[stock],
            )

            stock_features = features[mask]
            stock_labels = targets[
                mask,
                target_column,
            ]

            self.features_per_stock.append(
                stock_features
            )

            self.labels_per_stock.append(
                stock_labels
            )

        # Number of valid windows for each stock.
        self.lookup_margins = []

        total = 0

        for stock_features in self.features_per_stock:

            n = max(
                0,
                stock_features.shape[0] - self.window - 1,
            )

            total += n
            self.lookup_margins.append(total)

        self.n = total

    def __len__(self):
        return self.n

    def _locate(self, idx: int):

        if idx < 0 or idx >= self.n:
            raise IndexError(
                f"Index {idx} out of range."
            )

        previous = 0

        for stock_id, margin in enumerate(
            self.lookup_margins
        ):

            if idx < margin:

                local_idx = idx - previous

                return stock_id, local_idx

            previous = margin

        raise RuntimeError(
            "Could not locate dataset index."
        )

    def __getitem__(self, idx: int):

        stock_id, local_idx = self._locate(idx)

        features = self.features_per_stock[stock_id]
        labels = self.labels_per_stock[stock_id]

        current = local_idx + self.window

        x = features[
            current - self.window:
            current
        ]

        y = labels[current]

        return (
            torch.from_numpy(
                np.asarray(
                    x,
                    dtype=np.float32,
                )
            ),
            torch.tensor(
                int(y),
                dtype=torch.long,
            ),
        )


def get_fi2010_loaders(
    h5_path: str,
    split: int,
    horizon: int = 10,
    window: int = 15,
    batch_size: int = 128,
    normalization: Optional[str] = "std",
    shuffle_train: bool = True,
    shuffle_test: bool = False,
    num_workers: int = 0,
):

    train_dataset = FI2010WalkForward(
        h5_path=h5_path,
        split=split,
        train=True,
        window=window,
        horizon=horizon,
        normalization=normalization,
    )

    test_dataset = FI2010WalkForward(
        h5_path=h5_path,
        split=split,
        train=False,
        window=window,
        horizon=horizon,
        normalization=normalization,
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=shuffle_test,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, test_loader