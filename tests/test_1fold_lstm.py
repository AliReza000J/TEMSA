from pathlib import Path

import yaml

from training.run_9fold import run_fold


CONFIG_PATH = Path("configs/default.yaml")


with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)


# ---------------------------------------------------------
# LSTM baseline
# ---------------------------------------------------------

cfg["model"]["name"] = "lstm"
cfg["model"]["backbone"] = "lstm"

result = run_fold(
    cfg=cfg,
    fold=0,
    seed=42,
    horizon=100,
)

print()
print("LSTM fold-1 result:")
print(result)


# ---------------------------------------------------------
# TEMSA-LSTM
# ---------------------------------------------------------

cfg["model"]["name"] = "temsa"
cfg["model"]["backbone"] = "lstm"

result = run_fold(
    cfg=cfg,
    fold=0,
    seed=42,
    horizon=100,
)

print()
print("TEMSA-LSTM fold-1 result:")
print(result)