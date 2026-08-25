from __future__ import annotations

import copy
import yaml

from training.run_9fold import (
    run_seeds,
    save_results,
    print_summary,
)


ABLATIONS = {
    "no_relu": {
        "depths": [3, 5, 10, 15],
        "learnable_weights": True,
        "use_aggregation_relu": False,
        "force_full_window_depth": True,
        "dropout": 0.5,
    },

    "no_dropout": {
        "depths": [3, 5, 10, 15],
        "learnable_weights": True,
        "use_aggregation_relu": True,
        "force_full_window_depth": True,
        "dropout": 0.0,
    },

    "fixed_weights": {
        "depths": [3, 5, 10, 15],
        "learnable_weights": False,
        "use_aggregation_relu": True,
        "force_full_window_depth": True,
        "dropout": 0.5,
    },

    "depths_3-5-10": {
        "depths": [3, 5, 10],
        "learnable_weights": True,
        "use_aggregation_relu": True,
        "force_full_window_depth": False,
        "dropout": 0.5,
    },
}


def main():

    with open(
        "configs/default.yaml",
        "r",
        encoding="utf-8",
    ) as f:
        base_cfg = yaml.safe_load(f)

    horizon = 10

    for ablation_name, settings in ABLATIONS.items():

        cfg = copy.deepcopy(base_cfg)

        cfg["experiment"] = {
            "name": (
                f"temsa_cnn_"
                f"{ablation_name}_"
                f"h10"
            )
        }

        temsa_cfg = cfg["model"]["temsa"]

        temsa_cfg["depths"] = settings["depths"]

        temsa_cfg["learnable_weights"] = (
            settings["learnable_weights"]
        )

        temsa_cfg["use_aggregation_relu"] = (
            settings["use_aggregation_relu"]
        )

        temsa_cfg["force_full_window_depth"] = (
            settings["force_full_window_depth"]
        )

        temsa_cfg["dropout"] = (
            settings["dropout"]
        )

        print()
        print("#" * 90)
        print(
            "STARTING TEMSA-CNN ABLATION | "
            f"name={ablation_name} | "
            f"horizon={horizon}"
        )
        print("#" * 90)

        print(
            f"Depths: {temsa_cfg['depths']}"
        )

        print(
            "Learnable weights: "
            f"{temsa_cfg['learnable_weights']}"
        )

        print(
            "Aggregation ReLU: "
            f"{temsa_cfg['use_aggregation_relu']}"
        )

        print(
            "Force full window: "
            f"{temsa_cfg['force_full_window_depth']}"
        )

        print(
            f"Dropout: {temsa_cfg['dropout']}"
        )

        (
            results,
            seed_summaries,
            overall_summary,
        ) = run_seeds(
            cfg=cfg,
            horizon=horizon,
        )

        print_summary(
            results,
            seed_summaries,
            overall_summary,
        )

        save_results(
            cfg=cfg,
            results=results,
            seed_summaries=seed_summaries,
            overall_summary=overall_summary,
        )


if __name__ == "__main__":
    main()