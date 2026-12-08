# ELEC70129 Deep Learning coursework, Part A

Tactile perception from GelSight images: shape classification and contact force regression.

## Contents

| Path | What it holds |
|---|---|
| `01_data.ipynb` | Task 1: data checks, exploration, train/val/test splits |
| `02_shape.ipynb` | Task 2: shape classification (4 CNNs, extra comparison axes, test run) |
| `03_force.ipynb` | Tasks 3 and 4: force regression and hyperparameter tuning |
| `splits/` | Split files and training statistics |
| `results/` | CSV results written by the notebooks |
| `figures/` | Figures written by the notebooks |
| `tools/` | Helper scripts (headless notebook runner, tuning runner, results comparison) |

The dataset (`data/`) and trained weights (`checkpoints/`) are not stored in this repository.

## Setup

Python 3.12. Install the packages in `requirements.txt`, then put the dataset in `data/Tactile_DL_2027/`.
