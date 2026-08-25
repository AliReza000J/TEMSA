from __future__ import annotations

import csv
import json
import os

import numpy as np
import torch

from datasets.fi2010 import get_fi2010_loaders
from models.factory import build_model
from training.trainer import (
    build_loss,
    build_optimizer,
    build_scheduler,
    train_one_epoch,
    evaluate,
    set_seed,
)


def get_experiment_name(cfg) -> str:
    experiment_cfg = cfg.get(
        "experiment",
        {},
    )

    explicit_name = experiment_cfg.get(
        "name"
    )

    if explicit_name:
        return explicit_name

    model_name = cfg["model"]["name"].lower()
    backbone_name = cfg["model"].get(
        "backbone",
        "",
    ).lower()

    if model_name == "temsa":
        return f"temsa_{backbone_name}"

    return model_name


def get_device(cfg):
    requested = cfg.get("device", "cpu").lower()

    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")

    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def run_fold(
    cfg,
    fold: int,
    seed: int,
    horizon: int,
):

    set_seed(seed)

    device = get_device(cfg)

    dataset_cfg = cfg["dataset"]

    train_loader, test_loader = get_fi2010_loaders(
        h5_path=dataset_cfg["path"],
        split=fold,
        horizon=horizon,
        window=dataset_cfg["window"],
        batch_size=dataset_cfg["batch_size"],
        normalization=dataset_cfg["normalization"],
        shuffle_train=True,
        shuffle_test=False,
    )

    model = build_model(cfg).to(device)

# ###
#     print("\nInitial TABL parameters:")
#     print("lambda:", model.tabl.l.item())

#     print(
#         "BL1 W1 norm:",
#         torch.linalg.matrix_norm(model.bl1.W1).item(),
#     )

#     print(
#         "BL1 W2 norm:",
#         torch.linalg.matrix_norm(model.bl1.W2).item(),
#     )

#     print(
#         "BL2 W1 norm:",
#         torch.linalg.matrix_norm(model.bl2.W1).item(),
#     )

#     print(
#         "BL2 W2 norm:",
#         torch.linalg.matrix_norm(model.bl2.W2).item(),
#     )

#     print(
#         "TABL W1 norm:",
#         torch.linalg.matrix_norm(model.tabl.W1).item(),
#     )

#     print(
#         "TABL W norm:",
#         torch.linalg.matrix_norm(model.tabl.W).item(),
#     )

#     print(
#         "TABL W2 norm:",
#         torch.linalg.matrix_norm(model.tabl.W2).item(),
#     )
# ###

    criterion = build_loss(
        cfg,
        train_loader=train_loader,
    ).to(device)

# ###
#     print()
#     print("Loss:", type(criterion).__name__)

#     if hasattr(criterion, "weight"):
#         print(
#             "Loss class weights:",
#             criterion.weight.detach().cpu().tolist(),
#         )
# ###

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    epochs = int(cfg["training"]["epochs"])

    print()
    print("=" * 70)
    print(
        f"Fold {fold + 1}/{cfg['evaluation']['folds']} | "
        f"seed={seed} | "
        f"horizon={horizon} | "
        f"device={device}"
    )
    print(
        f"Train samples: {len(train_loader.dataset)} | "
        f"Test samples: {len(test_loader.dataset)}"
    )
    print("=" * 70)

    final_metrics = None

    for epoch in range(1, epochs + 1):

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
        )

        final_metrics = metrics

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.5f} | "
            f"test_loss={metrics['loss']:.5f} | "
            f"F1={metrics['f1_macro']:.4f}"
        )

        if scheduler is not None:
            scheduler.step()
# ###
#     print("\nFinal TABL parameters:")
#     print("lambda:", model.tabl.l.item())
# ###
    return {
        "fold": fold + 1,
        "seed": seed,
        "horizon": horizon,
        "epoch": epochs,
        "accuracy": final_metrics["accuracy"],
        "precision_macro": final_metrics["precision_macro"],
        "recall_macro": final_metrics["recall_macro"],
        "f1_macro": final_metrics["f1_macro"],
        "kappa": final_metrics["kappa"],
    }


def summarize_results(results):

    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "kappa",
    ]

    summary = {}

    for metric in metrics:

        values = np.array(
            [r[metric] for r in results],
            dtype=np.float64,
        )

        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "values": values.tolist(),
        }

    return summary


def run_9fold(
    cfg,
    seed: int | None = None,
    horizon: int | None = None,
):

    if seed is None:
        seed = int(cfg["seed"])

    if horizon is None:
        horizon = int(cfg["dataset"]["horizons"][0])

    folds = int(cfg["evaluation"]["folds"])

    results = []

    for fold in range(folds):

        result = run_fold(
            cfg=cfg,
            fold=fold,
            seed=seed,
            horizon=horizon,
        )

        results.append(result)

    summary = summarize_results(results)

    return results, summary


def run_seeds(
    cfg,
    horizon: int | None = None,
):

    if horizon is None:
        horizon = int(cfg["dataset"]["horizons"][0])

    seeds = [
        int(seed)
        for seed in cfg["training"]["seeds"]
    ]

    all_results = []
    seed_summaries = {}

    for seed in seeds:

        print()
        print("#" * 78)
        print(
            f"EXPERIMENT | "
            f"model={get_experiment_name(cfg)} | "
            f"horizon={horizon} | "
            f"seed={seed}"
        )
        print("#" * 78)

        results, summary = run_9fold(
            cfg=cfg,
            seed=seed,
            horizon=horizon,
        )

        all_results.extend(results)
        seed_summaries[str(seed)] = summary

    overall_summary = summarize_results(all_results)

    return (
        all_results,
        seed_summaries,
        overall_summary,
    )


def save_results(
    cfg,
    results,
    seed_summaries,
    overall_summary,
):

    output_dir = cfg["output"]["directory"]

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    experiment_name = get_experiment_name(cfg)

    horizon = int(results[0]["horizon"])

    seeds = sorted(
        {
            int(r["seed"])
            for r in results
        }
    )

    folds = int(cfg["evaluation"]["folds"])

    seed_tag = "-".join(
        str(seed)
        for seed in seeds
    )

    base_name = (
        f"{experiment_name}"
        f"_h{horizon}"
        f"_seeds{seed_tag}"
        f"_{folds}fold"
    )

    json_path = os.path.join(
        output_dir,
        f"{base_name}.json",
    )

    csv_path = os.path.join(
        output_dir,
        f"{base_name}.csv",
    )

    payload = {
        "experiment": experiment_name,
        "model": cfg["model"],
        "horizon": horizon,
        "seeds": seeds,
        "folds": folds,
        "epochs": int(cfg["training"]["epochs"]),
        "optimizer": cfg["training"]["optimizer"],
        "learning_rate": float(
            cfg["training"]["learning_rate"]
        ),
        "weight_decay": float(
            cfg["training"]["weight_decay"]
        ),
        "loss": cfg["training"]["loss"]["name"],
        "scheduler": cfg["training"]["scheduler"],
        "normalization": cfg["dataset"]["normalization"],
        "class_resampling": bool(
            cfg["dataset"].get(
                "class_resampling",
                False,
            )
        ),
        "model_selection": "final_epoch",
        "results": results,
        "seed_summaries": seed_summaries,
        "overall_summary": overall_summary,
    }

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
        )

    fieldnames = [
        "fold",
        "seed",
        "horizon",
        "epoch",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "kappa",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print()
    print("Results saved:")
    print(f"  JSON: {json_path}")
    print(f"  CSV : {csv_path}")


def print_summary(
    results,
    seed_summaries,
    overall_summary,
):

    print()
    print("=" * 82)
    print("9-FOLD ANCHORED FORWARD EVALUATION")
    print("=" * 82)

    print(
        f"{'Seed':<8}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'Kappa':>12}"
    )

    print("-" * 82)

    for seed, summary in seed_summaries.items():

        print(
            f"{seed:<8}"
            f"{100 * summary['precision_macro']['mean']:>11.2f}%"
            f"{100 * summary['recall_macro']['mean']:>11.2f}%"
            f"{100 * summary['f1_macro']['mean']:>11.2f}%"
            f"{summary['kappa']['mean']:>12.4f}"
        )

    print("-" * 82)

    print(
        f"{'Overall':<8}"
        f"{100 * overall_summary['precision_macro']['mean']:>11.2f}%"
        f"{100 * overall_summary['recall_macro']['mean']:>11.2f}%"
        f"{100 * overall_summary['f1_macro']['mean']:>11.2f}%"
        f"{overall_summary['kappa']['mean']:>12.4f}"
    )

    print(
        f"{'Std':<8}"
        f"{100 * overall_summary['precision_macro']['std']:>11.2f}%"
        f"{100 * overall_summary['recall_macro']['std']:>11.2f}%"
        f"{100 * overall_summary['f1_macro']['std']:>11.2f}%"
        f"{overall_summary['kappa']['std']:>12.4f}"
    )

    print("=" * 82)