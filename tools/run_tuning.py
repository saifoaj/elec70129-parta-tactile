# Runs the Task 4 search outside VS Code: executes 03_force.ipynb's setup cells (everything before the
# training section) and its tuning cell, unchanged. Start it from the PartA folder:
#   MPLBACKEND=Agg nohup caffeinate -is .venv/bin/python -u tools/run_tuning.py >> results/tuning_log.txt 2>&1 &
# Optional model names restrict the search, e.g. `tools/run_tuning.py resnet18` (default: every model in TUNE_MODELS).
# Finished trials are read back from results/tuning_<model>_trials.csv, so a restart continues where it stopped.
import json, sys

nb = json.load(open("03_force.ipynb"))
cells = nb["cells"]
text = lambda c: "".join(c["source"])
stop = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown"
            and (text(c).startswith("## 4.") or text(c).startswith("## Train the 4 models")))
setup = [text(c) for c in cells[:stop] if c["cell_type"] == "code"]
tuning = [text(c) for c in cells if c["cell_type"] == "code" and "def tune(name)" in text(c)]
assert len(tuning) == 1, "expected exactly one Task 4 tuning cell"
tuning = tuning[0]
if sys.argv[1:]:
    line = 'TUNE_MODELS = ["smallresnet", "resnet18"]'
    assert tuning.count(line) == 1
    tuning = tuning.replace(line, f"TUNE_MODELS = {sys.argv[1:]!r}")
g = {"__name__": "__main__", "display": print}
for src in setup + [tuning]:
    exec(compile(src, "03_force.ipynb", "exec"), g)
