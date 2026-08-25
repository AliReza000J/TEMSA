from __future__ import annotations

import torch.nn as nn

from .backbones.cnn import CNNBackbone
from .backbones.lstm import LSTMBackbone
from .backbones.tabl import CTABLBackbone
from .backbones.bof import BoFBackbone

from .classifier import CNNClassifier, LSTMClassifier

from .temsa_cnn import TEMSA_CNN
from .temsa_lstm import TEMSA_LSTM
from .temsa_bof import TEMSA_BoF
from .temsa_tabl import TEMSA_TABL
from .tabl_baseline import CTABL
from .temsa_cnn_independent import TEMSA_CNN_Independent

def build_cnn(cfg) -> CNNClassifier:
    dataset_cfg = cfg["dataset"]
    cnn_cfg = cfg["model"]["cnn"]
    temsa_cfg = cfg["model"]["temsa"]

    return CNNClassifier(
        input_dim=dataset_cfg["input_dim"],
        channels=cnn_cfg["channels"],
        kernel_size=cnn_cfg["kernel_size"],
        hidden_dim=temsa_cfg["classifier_hidden_dim"],
        num_classes=dataset_cfg["num_classes"],
        dropout=temsa_cfg["dropout"],
    )


def build_lstm(cfg) -> LSTMClassifier:
    dataset_cfg = cfg["dataset"]
    lstm_cfg = cfg["model"]["lstm"]
    temsa_cfg = cfg["model"]["temsa"]

    return LSTMClassifier(
        input_dim=dataset_cfg["input_dim"],
        hidden_dim=lstm_cfg["hidden_dim"],
        num_layers=lstm_cfg["num_layers"],
        hidden_classifier_dim=temsa_cfg["classifier_hidden_dim"],
        num_classes=dataset_cfg["num_classes"],
        dropout=temsa_cfg["dropout"],
    )


def build_temsa_cnn(cfg) -> TEMSA_CNN:
    dataset_cfg = cfg["dataset"]
    cnn_cfg = cfg["model"]["cnn"]
    temsa_cfg = cfg["model"]["temsa"]

    channels = cnn_cfg["channels"]

    def backbone_factory():
        return CNNBackbone(
            input_dim=dataset_cfg["input_dim"],
            channels=channels,
            kernel_size=cnn_cfg["kernel_size"],
        )

    return TEMSA_CNN(
        backbone_factory=backbone_factory,
        feature_dim=channels,
        input_dim=dataset_cfg["input_dim"],
        window=dataset_cfg["window"],
        depths=temsa_cfg["depths"],
        num_classes=dataset_cfg["num_classes"],
        dropout=temsa_cfg["dropout"],
        classifier_hidden_dim=temsa_cfg[
            "classifier_hidden_dim"
        ],
        learnable_weights=temsa_cfg.get(
            "learnable_weights",
            True,
        ),
        use_aggregation_relu=temsa_cfg.get(
            "use_aggregation_relu",
            True,
        ),
        force_full_window_depth=temsa_cfg.get(
            "force_full_window_depth",
            True,
        ),
    )


def build_temsa_cnn_independent(
    cfg
) -> TEMSA_CNN_Independent:

    dataset_cfg = cfg["dataset"]
    cnn_cfg = cfg["model"]["cnn"]
    temsa_cfg = cfg["model"]["temsa"]

    channels = cnn_cfg["channels"]

    def backbone_factory():

        return CNNBackbone(
            input_dim=dataset_cfg[
                "input_dim"
            ],
            channels=channels,
            kernel_size=cnn_cfg[
                "kernel_size"
            ],
        )

    return TEMSA_CNN_Independent(
        backbone_factory=backbone_factory,
        feature_dim=channels,
        input_dim=dataset_cfg[
            "input_dim"
        ],
        window=dataset_cfg[
            "window"
        ],
        depths=temsa_cfg[
            "depths"
        ],
        num_classes=dataset_cfg[
            "num_classes"
        ],
        dropout=temsa_cfg[
            "dropout"
        ],
        classifier_hidden_dim=temsa_cfg[
            "classifier_hidden_dim"
        ],
        learnable_weights=temsa_cfg.get(
            "learnable_weights",
            True,
        ),
        use_aggregation_relu=temsa_cfg.get(
            "use_aggregation_relu",
            True,
        ),
        force_full_window_depth=temsa_cfg.get(
            "force_full_window_depth",
            True,
        ),
    )


def build_temsa_lstm(cfg) -> TEMSA_LSTM:
    dataset_cfg = cfg["dataset"]
    lstm_cfg = cfg["model"]["lstm"]
    temsa_cfg = cfg["model"]["temsa"]

    hidden_dim = lstm_cfg["hidden_dim"]

    def backbone_factory():
        return LSTMBackbone(
            input_dim=dataset_cfg["input_dim"],
            hidden_size=hidden_dim,
            num_layers=lstm_cfg["num_layers"],
            dropout=lstm_cfg.get("dropout", 0.0),
        )

    return TEMSA_LSTM(
        backbone_factory=backbone_factory,
        feature_dim=hidden_dim,
        input_dim=dataset_cfg["input_dim"],
        window=dataset_cfg["window"],
        depths=temsa_cfg["depths"],
        num_classes=dataset_cfg["num_classes"],
        dropout=temsa_cfg["dropout"],
        classifier_hidden_dim=temsa_cfg["classifier_hidden_dim"],
    )


def build_tabl(cfg) -> CTABL:
    dataset_cfg = cfg["dataset"]
    tabl_cfg = cfg["model"]["tabl"]

    return CTABL(
        input_dim=dataset_cfg["input_dim"],
        window=dataset_cfg["window"],
        num_classes=dataset_cfg["num_classes"],
        dropout=float(tabl_cfg["dropout"]),
    )

def build_temsa_tabl(cfg) -> TEMSA_TABL:
    dataset_cfg = cfg["dataset"]
    tabl_cfg = cfg["model"]["tabl"]
    temsa_cfg = cfg["model"]["temsa"]

    def backbone_factory():
        return CTABLBackbone(
            input_dim=dataset_cfg["input_dim"],
            window=dataset_cfg["window"],
            num_classes=dataset_cfg["num_classes"],
            dropout=0.0,
        )

    return TEMSA_TABL(
        backbone_factory=backbone_factory,
        input_dim=dataset_cfg["input_dim"],
        window=dataset_cfg["window"],
        depths=temsa_cfg["depths"],
        num_classes=dataset_cfg["num_classes"],
        dropout=float(
            tabl_cfg["dropout"]
        ),
    )


def build_bof(cfg) -> BoFBackbone:
    dataset_cfg = cfg["dataset"]
    bof_cfg = cfg["model"]["bof"]

    return BoFBackbone(
        input_dim=dataset_cfg["input_dim"],
        window=dataset_cfg["window"],
        num_classes=dataset_cfg["num_classes"],
        split_horizon=int(
            bof_cfg.get("split_horizon", 5)
        ),
        n_codewords=int(
            bof_cfg.get("n_codewords", 256)
        ),
        n_conv=int(
            bof_cfg.get("n_conv", 256)
        ),
        use_scaling=bool(
            bof_cfg.get("use_scaling", True)
        ),
        dropout=float(
            bof_cfg.get("dropout", 0.5)
        ),
    )


def build_temsa_bof(cfg) -> TEMSA_BoF:
    dataset_cfg = cfg["dataset"]
    bof_cfg = cfg["model"]["bof"]
    temsa_cfg = cfg["model"]["temsa"]

    def backbone_factory():
        return BoFBackbone(
            input_dim=dataset_cfg["input_dim"],
            window=dataset_cfg["window"],
            num_classes=dataset_cfg["num_classes"],
            split_horizon=int(
                bof_cfg.get("split_horizon", 5)
            ),
            n_codewords=int(
                bof_cfg.get("n_codewords", 256)
            ),
            n_conv=int(
                bof_cfg.get("n_conv", 256)
            ),
            use_scaling=bool(
                bof_cfg.get("use_scaling", True)
            ),
            dropout=float(
                bof_cfg.get("dropout", 0.5)
            ),
        )

    return TEMSA_BoF(
        backbone_factory=backbone_factory,
        input_dim=dataset_cfg["input_dim"],
        window=dataset_cfg["window"],
        depths=temsa_cfg["depths"],
        num_classes=dataset_cfg["num_classes"],
    )


def build_model(cfg) -> nn.Module:
    name = cfg["model"]["name"].lower()
    backbone = cfg["model"].get("backbone", "").lower()

    if name == "temsa":
        if backbone == "cnn":
            return build_temsa_cnn(cfg)

        if backbone == "lstm":
            return build_temsa_lstm(cfg)

        if backbone == "tabl":
            return build_temsa_tabl(cfg)

        if backbone == "bof":
            return build_temsa_bof(cfg)
        
        raise ValueError(
            f"Unsupported TEMSA backbone: {backbone}"
        )

    if name == "temsa_independent":

        if backbone == "cnn":
            return build_temsa_cnn_independent(cfg)

        raise ValueError(
            f"Unsupported independent "
            f"TEMSA backbone: {backbone}"
        )

    if name == "cnn":
        return build_cnn(cfg)

    if name == "lstm":
        return build_lstm(cfg)

    if name == "tabl":
        return build_tabl(cfg)

    if name == "bof":
        return build_bof(cfg)

    raise ValueError(
        f"Unsupported model configuration: "
        f"name={name}, backbone={backbone}"
    )


