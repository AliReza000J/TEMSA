from __future__ import annotations

import csv
import json
import os
import time
from copy import deepcopy

import numpy as np
import torch
import yaml

from datasets.fi2010 import get_fi2010_loaders
from models.factory import build_model
from training.trainer import set_seed


# ============================================================
# Fixed benchmark protocol
# ============================================================

SEED = 42
HORIZON = 10

# Human-readable fold number.
FOLD_NUMBER = 9

# Existing dataset code uses zero-based split indexing.
FOLD_INDEX = FOLD_NUMBER - 1

CONFIG_PATH = "configs/default.yaml"

# ------------------------------------------------------------
# Timing protocol
# ------------------------------------------------------------

WARMUP_ITERATIONS = 100
MEASURED_ITERATIONS = 1000

# Batch size is intentionally fixed to 1 because the paper
# reports per-sample inference latency.
BATCH_SIZE = 1


# ============================================================
# Device
# ============================================================

def get_device(cfg):
    requested = cfg.get("device", "cpu").lower()

    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")

    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# MPS / CUDA synchronization
# ============================================================

def synchronize(device):
    """
    Synchronize asynchronous accelerator execution.

    This is essential for reliable wall-clock timing on MPS.
    """

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


# ============================================================
# Model configurations
# ============================================================

def make_model_configs(cfg):
    """
    Build the exact three models used in the efficiency study.

    1. TEMSA-CNN
    2. TEMSA-CNN-Independent
    3. CNN baseline
    """

    configs = {}

    # --------------------------------------------------------
    # 1. TEMSA-CNN
    # --------------------------------------------------------

    temsa_cfg = deepcopy(cfg)

    temsa_cfg["model"]["name"] = "temsa"
    temsa_cfg["model"]["backbone"] = "cnn"

    configs["temsa-cnn"] = temsa_cfg

    # --------------------------------------------------------
    # 2. TEMSA-CNN-Independent
    # --------------------------------------------------------

    independent_cfg = deepcopy(cfg)

    independent_cfg["model"]["name"] = "temsa_independent"
    independent_cfg["model"]["backbone"] = "cnn"

    configs["temsa-cnn-independent"] = independent_cfg

    # --------------------------------------------------------
    # 3. CNN baseline
    # --------------------------------------------------------

    cnn_cfg = deepcopy(cfg)

    cnn_cfg["model"]["name"] = "cnn"
    cnn_cfg["model"]["backbone"] = "cnn"

    configs["cnn-baseline"] = cnn_cfg

    return configs


# ============================================================
# Parameter count
# ============================================================

def count_parameters(model):
    """
    Number of trainable parameters.
    """

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# Exact FLOPs for current TEMSA-CNN / CNN architectures
# ============================================================

def linear_flops(
    in_features: int,
    out_features: int,
    batch_size: int = 1,
) -> int:
    """
    FLOPs for a Linear layer.

    One multiply + one add = 2 FLOPs.
    Bias addition is counted as one FLOP.
    """

    return batch_size * (
        2 * in_features * out_features
        + out_features
    )


def conv1d_flops(
    batch_size: int,
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    output_length: int,
    count_bias: bool = True,
) -> int:
    """
    FLOPs for Conv1d.

    Each output element requires:
        kernel_size * in_channels
    multiplications and approximately the same number of
    additions.

    Therefore:
        2 * Cin * K
    FLOPs per output element.

    Bias addition is optionally counted.
    """

    flops_per_output = (
        2
        * in_channels
        * kernel_size
    )

    if count_bias:
        flops_per_output += 1

    return (
        batch_size
        * out_channels
        * output_length
        * flops_per_output
    )


def count_cnn_baseline_flops(
    model,
    sample,
) -> int:
    """
    Exact analytical FLOPs for CNNClassifier.

    Architecture:

        [B,T,D]
          |
        Conv1d
          |
        tanh
          |
        GAP
          |
        FC1
          |
        ReLU
          |
        FC2
    """

    batch_size, window, input_dim = sample.shape

    conv = model.conv
    fc1 = model.fc1
    fc2 = model.fc2

    # --------------------------------------------------------
    # Conv1d
    # --------------------------------------------------------

    output_length = window

    flops = conv1d_flops(
        batch_size=batch_size,
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size[0],
        output_length=output_length,
        count_bias=conv.bias is not None,
    )

    # --------------------------------------------------------
    # tanh
    #
    # Nonlinear activation FLOPs are implementation-dependent.
    # We report the standard MAC-based FLOP convention and
    # therefore do not include transcendental activation cost.
    # --------------------------------------------------------

    # --------------------------------------------------------
    # AdaptiveAvgPool1d
    #
    # Approximate arithmetic cost:
    # one sum per temporal position.
    # For the fixed architecture this is very small compared
    # with convolution/linear layers.
    # --------------------------------------------------------

    channels = conv.out_channels

    flops += (
        batch_size
        * channels
        * max(window - 1, 0)
    )

    # --------------------------------------------------------
    # FC1
    # --------------------------------------------------------

    flops += linear_flops(
        in_features=fc1.in_features,
        out_features=fc1.out_features,
        batch_size=batch_size,
    )

    # --------------------------------------------------------
    # FC2
    # --------------------------------------------------------

    flops += linear_flops(
        in_features=fc2.in_features,
        out_features=fc2.out_features,
        batch_size=batch_size,
    )

    # ReLU / dropout are excluded from the MAC-based FLOP
    # convention.

    return int(flops)


def count_temsa_cnn_flops(
    model,
    sample,
) -> int:
    """
    Exact analytical forward FLOPs for TEMSA-CNN.

    The current architecture has:

        one shared CNN backbone
        executed once per temporal branch.

    With depths = {3,5,10,15}:

        4 backbone executions.

    The backbone parameters are shared, but its computation is
    performed four times.
    """

    batch_size, window, input_dim = sample.shape

    backbone = model.backbone

    conv = backbone.conv

    # --------------------------------------------------------
    # Four temporal branches
    #
    # IMPORTANT:
    # Shared parameters do NOT mean one CNN computation.
    #
    # The same CNN is executed once for every depth.
    # --------------------------------------------------------

    num_branches = len(model.depths)

    flops = 0

    for _ in range(num_branches):

        flops += conv1d_flops(
            batch_size=batch_size,
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size[0],
            output_length=window,
            count_bias=conv.bias is not None,
        )

    # --------------------------------------------------------
    # GAP after feature aggregation
    # --------------------------------------------------------

    channels = conv.out_channels

    flops += (
        batch_size
        * channels
        * max(window - 1, 0)
    )

    # --------------------------------------------------------
    # Classification head
    # --------------------------------------------------------

    flops += linear_flops(
        in_features=model.fc1.in_features,
        out_features=model.fc1.out_features,
        batch_size=batch_size,
    )

    flops += linear_flops(
        in_features=model.fc2.in_features,
        out_features=model.fc2.out_features,
        batch_size=batch_size,
    )

    return int(flops)


def count_temsa_cnn_independent_flops(
    model,
    sample,
) -> int:
    """
    Exact analytical forward FLOPs for
    TEMSA-CNN-Independent.

    Each temporal branch has its own CNN backbone, but all
    branches are executed exactly once.

    Therefore the total backbone FLOPs are the same as
    TEMSA-CNN with the same number of branches.
    """

    batch_size, window, input_dim = sample.shape

    flops = 0

    # --------------------------------------------------------
    # Independent CNN branches
    # --------------------------------------------------------

    for depth in model.depths:

        backbone = model.backbones[
            str(depth)
        ]

        conv = backbone.conv

        flops += conv1d_flops(
            batch_size=batch_size,
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size[0],
            output_length=window,
            count_bias=conv.bias is not None,
        )

    # --------------------------------------------------------
    # GAP
    # --------------------------------------------------------

    channels = model.feature_dim

    flops += (
        batch_size
        * channels
        * max(window - 1, 0)
    )

    # --------------------------------------------------------
    # Classification head
    # --------------------------------------------------------

    flops += linear_flops(
        in_features=model.fc1.in_features,
        out_features=model.fc1.out_features,
        batch_size=batch_size,
    )

    flops += linear_flops(
        in_features=model.fc2.in_features,
        out_features=model.fc2.out_features,
        batch_size=batch_size,
    )

    return int(flops)


def count_model_flops(model_name, model, sample):

    if model_name == "cnn-baseline":

        return count_cnn_baseline_flops(
            model,
            sample,
        )

    if model_name == "temsa-cnn":

        return count_temsa_cnn_flops(
            model,
            sample,
        )

    if model_name == "temsa-cnn-independent":

        return count_temsa_cnn_independent_flops(
            model,
            sample,
        )

    raise ValueError(
        f"Unsupported model for FLOPs: {model_name}"
    )


# ============================================================
# Inference benchmark
# ============================================================

def benchmark_inference(
    model,
    sample,
    device,
    warmup=WARMUP_ITERATIONS,
    iterations=MEASURED_ITERATIONS,
):
    """
    Measure single-sample inference latency.

    Protocol:
        - batch size = 1
        - model.eval()
        - torch.inference_mode()
        - accelerator synchronization
        - warm-up before timing
        - repeated timed forward passes

    Returns:
        Dictionary containing:
            mean latency
            median latency
            std latency
            throughput
    """

    model.eval()

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    with torch.inference_mode():

        for _ in range(warmup):
            _ = model(sample)

        # Make sure all asynchronous warm-up work is complete.
        synchronize(device)

    # --------------------------------------------------------
    # Timed inference
    # --------------------------------------------------------

    elapsed_times = []

    with torch.inference_mode():

        for _ in range(iterations):

            # Ensure previous accelerator work is finished.
            synchronize(device)

            start = time.perf_counter()

            _ = model(sample)

            # Ensure this forward pass is actually finished
            # before reading the timer.
            synchronize(device)

            end = time.perf_counter()

            elapsed_times.append(
                end - start
            )

    elapsed_times = np.asarray(
        elapsed_times,
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    mean_seconds = float(
        elapsed_times.mean()
    )

    median_seconds = float(
        np.median(elapsed_times)
    )

    std_seconds = float(
        elapsed_times.std(
            ddof=1
        )
    )

    mean_latency_ms = (
        mean_seconds * 1000.0
    )

    median_latency_ms = (
        median_seconds * 1000.0
    )

    std_latency_ms = (
        std_seconds * 1000.0
    )

    # --------------------------------------------------------
    # Throughput
    #
    # We derive throughput from mean latency rather than
    # median latency because it corresponds to the average
    # per-sample processing time.
    # --------------------------------------------------------

    throughput = (
        1.0 / mean_seconds
    )

    return {
        "latency_mean_ms": mean_latency_ms,
        "latency_median_ms": median_latency_ms,
        "latency_std_ms": std_latency_ms,
        "throughput_samples_per_sec": throughput,
    }


# ============================================================
# Benchmark one model
# ============================================================

def benchmark_model(
    model_name,
    model_cfg,
    sample,
    device,
):
    print()
    print("=" * 78)
    print(
        f"Benchmarking: {model_name}"
    )
    print("=" * 78)

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_model(
        model_cfg
    ).to(device)

    model.eval()

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    parameters = count_parameters(
        model
    )

    print(
        f"Parameters: {parameters:,}"
    )

    # --------------------------------------------------------
    # FLOPs
    # --------------------------------------------------------

    print("Calculating FLOPs...")

    flops = count_model_flops(
        model_name=model_name,
        model=model,
        sample=sample,
    )

    gflops = (
        flops / 1e9
    )

    print(
        f"GFLOPs/sample: "
        f"{gflops:.6f}"
    )

    # --------------------------------------------------------
    # Inference latency
    # --------------------------------------------------------

    print()
    print(
        "Measuring inference latency..."
    )

    print(
        f"Warm-up iterations : "
        f"{WARMUP_ITERATIONS}"
    )

    print(
        f"Measured iterations: "
        f"{MEASURED_ITERATIONS}"
    )

    timing = benchmark_inference(
        model=model,
        sample=sample,
        device=device,
        warmup=WARMUP_ITERATIONS,
        iterations=MEASURED_ITERATIONS,
    )

    print(
        f"Latency mean  : "
        f"{timing['latency_mean_ms']:.4f} ms/sample"
    )

    print(
        f"Latency median: "
        f"{timing['latency_median_ms']:.4f} ms/sample"
    )

    print(
        f"Latency std   : "
        f"{timing['latency_std_ms']:.4f} ms"
    )

    print(
        f"Throughput    : "
        f"{timing['throughput_samples_per_sec']:.2f} samples/s"
    )

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    del model

    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "model": model_name,
        "parameters": parameters,
        "gflops_per_sample": gflops,
        "inference_latency_mean_ms":
            timing["latency_mean_ms"],
        "inference_latency_median_ms":
            timing["latency_median_ms"],
        "inference_latency_std_ms":
            timing["latency_std_ms"],
        "throughput_samples_per_sec":
            timing["throughput_samples_per_sec"],
    }


# ============================================================
# Save results
# ============================================================

def save_results(
    results,
    output_dir="results",
):
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    base_name = (
        "efficiency_benchmark"
        "_h10"
        "_fold9"
        "_seed42"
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
        "protocol": {
            "seed": SEED,
            "horizon": HORIZON,
            "fold": FOLD_NUMBER,
            "fold_index": FOLD_INDEX,
            "device": "mps",
            "batch_size": BATCH_SIZE,
            "warmup_iterations":
                WARMUP_ITERATIONS,
            "measured_iterations":
                MEASURED_ITERATIONS,
            "metrics": [
                "Parameters",
                "GFLOPs/sample",
                "Inference latency",
                "Throughput",
            ],
            "latency_statistics": [
                "mean",
                "median",
                "std",
            ],
        },
        "results": results,
    }

    # --------------------------------------------------------
    # JSON
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    fieldnames = [
        "model",
        "parameters",
        "gflops_per_sample",
        "inference_latency_mean_ms",
        "inference_latency_median_ms",
        "inference_latency_std_ms",
        "throughput_samples_per_sec",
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

        writer.writerows(
            results
        )

    print()
    print("Results saved:")
    print(
        f"  JSON: {json_path}"
    )
    print(
        f"  CSV : {csv_path}"
    )


# ============================================================
# Pretty summary
# ============================================================

def print_summary(
    results,
    device,
):
    print()
    print("=" * 125)

    print(
        "EFFICIENCY BENCHMARK"
    )

    print(
        f"seed={SEED} | "
        f"horizon={HORIZON} | "
        f"fold={FOLD_NUMBER} | "
        f"device={str(device).upper()}"
    )

    print(
        f"batch_size={BATCH_SIZE} | "
        f"warmup={WARMUP_ITERATIONS} | "
        f"iterations={MEASURED_ITERATIONS}"
    )

    print("=" * 125)

    print(
        f"{'Model':<28}"
        f"{'Parameters':>16}"
        f"{'GFLOPs/sample':>18}"
        f"{'Mean ms':>14}"
        f"{'Median ms':>14}"
        f"{'Std ms':>12}"
        f"{'Throughput':>18}"
    )

    print("-" * 125)

    for result in results:

        print(
            f"{result['model']:<28}"
            f"{result['parameters']:>16,}"
            f"{result['gflops_per_sample']:>18.6f}"
            f"{result['inference_latency_mean_ms']:>14.4f}"
            f"{result['inference_latency_median_ms']:>14.4f}"
            f"{result['inference_latency_std_ms']:>12.4f}"
            f"{result['throughput_samples_per_sec']:>18.2f}"
        )

    print("=" * 125)


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Load the same default.yaml used by the experiments.
    # --------------------------------------------------------

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        cfg = yaml.safe_load(f)

    # --------------------------------------------------------
    # Fixed protocol
    # --------------------------------------------------------

    set_seed(SEED)

    cfg["seed"] = SEED

    device = get_device(
        cfg
    )

    if device.type != "mps":

        raise RuntimeError(
            "This benchmark is intended to run on MPS, "
            f"but the selected device is: {device}"
        )

    print()
    print("=" * 78)
    print(
        "TEMSA EFFICIENCY BENCHMARK"
    )
    print("=" * 78)

    print(
        f"Device  : {device}"
    )

    print(
        f"Seed    : {SEED}"
    )

    print(
        f"Horizon : {HORIZON}"
    )

    print(
        f"Fold    : {FOLD_NUMBER}"
    )

    print(
        f"Split   : {FOLD_INDEX}"
    )

    print(
        f"Batch   : {BATCH_SIZE}"
    )

    print(
        f"Warm-up : {WARMUP_ITERATIONS}"
    )

    print(
        f"Measure : {MEASURED_ITERATIONS}"
    )

    # --------------------------------------------------------
    # Load fold-9 test data.
    #
    # We do NOT train anything.
    # We only obtain one real input sample.
    # --------------------------------------------------------

    dataset_cfg = cfg["dataset"]

    _, test_loader = get_fi2010_loaders(
        h5_path=dataset_cfg["path"],
        split=FOLD_INDEX,
        horizon=HORIZON,
        window=dataset_cfg["window"],
        batch_size=BATCH_SIZE,
        normalization=dataset_cfg["normalization"],
        shuffle_train=False,
        shuffle_test=False,
    )

    # --------------------------------------------------------
    # Get one real FI-2010 sample.
    # --------------------------------------------------------

    batch = next(
        iter(test_loader)
    )

    if isinstance(
        batch,
        (tuple, list),
    ):

        x = batch[0]

    elif isinstance(
        batch,
        dict,
    ):

        if "x" in batch:

            x = batch["x"]

        elif "inputs" in batch:

            x = batch["inputs"]

        else:

            raise RuntimeError(
                "Could not find input tensor "
                "in batch dict."
            )

    else:

        raise RuntimeError(
            "Unexpected batch type: "
            f"{type(batch)}"
        )

    # --------------------------------------------------------
    # Exactly one sample.
    # --------------------------------------------------------

    x = x[:1].to(
        device
    )

    print()
    print(
        f"Benchmark input shape: "
        f"{tuple(x.shape)}"
    )

    # --------------------------------------------------------
    # Build model configurations.
    # --------------------------------------------------------

    model_configs = make_model_configs(
        cfg
    )

    # --------------------------------------------------------
    # Benchmark all three models.
    # --------------------------------------------------------

    results = []

    for (
        model_name,
        model_cfg,
    ) in model_configs.items():

        result = benchmark_model(
            model_name=model_name,
            model_cfg=model_cfg,
            sample=x,
            device=device,
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # Print final table.
    # --------------------------------------------------------

    print_summary(
        results,
        device,
    )

    # --------------------------------------------------------
    # Save results.
    # --------------------------------------------------------

    save_results(
        results
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()