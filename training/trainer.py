from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
)


def set_seed(seed: int):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.mps.is_available():
        torch.mps.manual_seed(seed)


def build_optimizer(model, cfg):

    return torch.optim.Adam(
        model.parameters(),
        lr=float(
            cfg["training"]["learning_rate"]
        ),
        weight_decay=float(
            cfg["training"]["weight_decay"]
        ),
    )


def build_scheduler(optimizer, cfg):

    scheduler_cfg = cfg["training"]["scheduler"]

    name = scheduler_cfg["name"].lower()

    if name == "exponential":

        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=float(
                scheduler_cfg["gamma"]
            ),
        )

    if name in {"none", "null"}:
        return None

    raise ValueError(
        f"Unsupported scheduler: {name}"
    )


def build_loss(cfg, train_loader=None):

    loss_cfg = cfg["training"]["loss"]
    name = loss_cfg["name"]

    if name == "cross_entropy":

        if loss_cfg.get("class_weighted", False):

            if train_loader is None:
                raise ValueError(
                    "train_loader is required for "
                    "class-weighted CrossEntropyLoss."
                )

            targets = []

            for _, y in train_loader:
                targets.append(
                    y.detach().cpu()
                )

            targets = torch.cat(targets)

            num_classes = int(
                cfg["dataset"]["num_classes"]
            )

            counts = torch.bincount(
                targets,
                minlength=num_classes,
            ).float()

            if torch.any(counts == 0):
                raise ValueError(
                    f"At least one class has zero samples: "
                    f"{counts.tolist()}"
                )

            # Inverse-frequency weights.
            #
            # weight_c = N / (C * count_c)
            #
            # Mean weight is therefore approximately 1.
            weights = (
                counts.sum()
                / (
                    num_classes
                    * counts
                )
            )

            # print()
            # print("Class counts:")
            # for c, count in enumerate(counts):
            #     print(
            #         f"  class {c}: "
            #         f"{int(count.item())}"
            #     )

            # print("Class weights:")
            # for c, weight in enumerate(weights):
            #     print(
            #         f"  class {c}: "
            #         f"{weight.item():.6f}"
            #     )

            return nn.CrossEntropyLoss(
                weight=weights
            )

        return nn.CrossEntropyLoss()

    raise ValueError(
        f"Unsupported loss: {name}"
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for x, y in loader:

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)

        loss = criterion(logits, y)

        loss.backward()

        optimizer.step()

        batch_size = x.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    y_true = []
    y_pred = []

    for x, y in loader:

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)

        loss = criterion(logits, y)

        pred = torch.argmax(
            logits,
            dim=1,
        )

        batch_size = x.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

        y_true.extend(
            y.cpu().numpy().tolist()
        )

        y_pred.extend(
            pred.cpu().numpy().tolist()
        )

    metrics = {
        "loss": (
            total_loss /
            max(total_samples, 1)
        ),
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "kappa": cohen_kappa_score(
            y_true,
            y_pred,
        ),
    }

    return metrics


def fit(
    model,
    train_loader,
    test_loader,
    cfg,
    device,
):

    criterion = build_loss(cfg)

    optimizer = build_optimizer(
        model,
        cfg,
    )

    scheduler = build_scheduler(
        optimizer,
        cfg,
    )

    epochs = int(
        cfg["training"]["epochs"]
    )

    history = []

    for epoch in range(1, epochs + 1):

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **test_metrics,
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.5f} | "
            f"test_loss={test_metrics['loss']:.5f} | "
            f"F1={test_metrics['f1_macro']:.4f}"
        )

        if scheduler is not None:
            scheduler.step()

    return history