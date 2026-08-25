import yaml

from training.run_9fold import (
    run_seeds,
    save_results,
    print_summary,
)


def main():

    with open(
        "configs/default.yaml",
        "r",
        encoding="utf-8",
    ) as f:
        cfg = yaml.safe_load(f)

    horizons = [
        int(h)
        for h in cfg["dataset"]["horizons"] 
    ]

    for horizon in horizons:

        print()
        print("#" * 90)
        print(
            f"STARTING MULTI-SEED / MULTI-HORIZON EXPERIMENT | "
            f"horizon={horizon}"
        )
        print("#" * 90)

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