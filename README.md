# ELEC70129 Deep Learning coursework, Part A (CID 02411750)

Tactile perception from GelSight images: shape classification and contact force regression.

| File | What it does |
|---|---|
| `01_data.ipynb` | Task 1: data checks, exploration, the train/val/test splits and training statistics (`splits/`) |
| `02_shape.ipynb` | Task 2: shape classification (4 CNNs, ablations, timing, resolution / training-set size / robustness axes, one-time test evaluation and failure analysis) |
| `03_force.ipynb` | Tasks 3 and 4: force regression (4 CNNs and a mean-force baseline, full-resolution comparison, hyperparameter search, one-time test evaluation) |
| `splits/` | The fixed splits (seed 42) and training-split statistics used by every notebook and by `predict.py` |
| `results/`, `figures/` | Every result table and figure the notebooks write |
| `tools/run_tuning.py` | Runs the Task 4 search from 03_force outside Jupyter (resumes from `results/tuning_*_trials.csv`) |
| `tools/run_notebook.py` | Runs a notebook top to bottom in a fresh kernel and saves its outputs |
| `tools/compare_results.py` | Compares two `results/` folders number by number (used to confirm a from-scratch rerun reproduces every result) |
| `tools/check_predict.py` | Checks the model folder's `predict.py` against the notebooks' own test predictions |
| `tools/make_zip.py` | Builds the submission zip (report, `code/`, model folder) in `submission/` and checks it |
| `tools/report_figures.py` | Draws the three report-only figures (`figures/report_*`: data overview, test confusion matrices, tuning summary) from `splits/`, `results/` and the dataset images |
| `submission/02411750/` | The model folder (`predict.py`, `requirements.txt`, force statistics, weights). In the submission zip it sits beside `code/` as `02411750/` |
| `submission/colab_check_02411750.ipynb` | Colab self-check of the model folder (dataset README, section 4.3); upload the submission zip when it asks |

## Running

Python 3.12 with the packages in `requirements.txt`. Put the released dataset in `data/Tactile_DL_2027/`, then run the notebooks in order, top to bottom.

- `RETRAIN = False` (top of 02 and 03) reuses runs saved in `results/` and `checkpoints/` and trains whatever is missing. Trained weights are not included (about 2.2 GB), so a fresh run retrains every model. Training is deterministic on the same hardware; all results were produced on an Apple M5 Pro (MPS).
- `RUN_TEST = True` runs the one-time test evaluation (section 9). It was switched on once, after every model and setting had been chosen on validation.
