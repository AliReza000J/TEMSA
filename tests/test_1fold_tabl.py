from pathlib import Path

import yaml

from training.run_9fold import run_fold


CONFIG_PATH = Path("configs/default.yaml")


with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)


# # ---------------------------------------------------------
# # TABL baseline
# # ---------------------------------------------------------

# cfg["model"]["name"] = "tabl"
# cfg["model"]["backbone"] = "tabl"

# result = run_fold(
#     cfg=cfg,
#     fold=0,
#     seed=42,
#     horizon=100,
# )

# print()
# print("TABL fold-1 result:")
# print(result)


# ---------------------------------------------------------
# TEMSA-TABL
# ---------------------------------------------------------

cfg["model"]["name"] = "temsa"
cfg["model"]["backbone"] = "tabl"

result = run_fold(
    cfg=cfg,
    fold=0,
    seed=42,
    horizon=100,
)

print()
print("TEMSA-TABL fold-1 result:")
print(result)