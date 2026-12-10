"""Check the model folder against the notebooks' own test predictions (run from the PartA folder).

Builds flat folders of the test-split images in a temporary folder (the layout the grader uses), runs
predict.py from inside the model folder for both tasks on the default device and on CPU, and compares
its output with results/resnet18_test_predictions.csv and results/force_resnet18_tuned_ep120_test_predictions.csv.

Usage:  .venv/bin/python tools/check_predict.py submission/02411750 42 44
        (model folder, shape seed, force seed)
"""
import shutil, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd

folder, shape_seed, force_seed = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3])
DATA = Path("data/Tactile_DL_2027").resolve()
tmp = Path(tempfile.mkdtemp(prefix="predict_check_"))

def flat_copy(split_csv, subdir, name):
    df = pd.read_csv(split_csv)
    df = df[df["split"] == "test"]
    dst = tmp / name
    dst.mkdir()
    for f in df["filename"]:
        shutil.copy(DATA / subdir / f, dst / Path(f).name)
    return dst, len(df)

shape_dir, n_shape = flat_copy("splits/shape_split.csv", "shape_classification", "shape")
force_dir, n_force = flat_copy("splits/force_split.csv", "force_regression", "force")

ref_shape = pd.read_csv("results/resnet18_test_predictions.csv")
ref_shape = ref_shape[ref_shape["seed"] == shape_seed].assign(filename=lambda d: d["filename"].map(lambda f: Path(f).name))
ref_force = pd.read_csv("results/force_resnet18_tuned_ep120_test_predictions.csv")
ref_force = ref_force[ref_force["seed"] == force_seed].assign(filename=lambda d: d["filename"].map(lambda f: Path(f).name))

ok = True
for device in ["auto", "cpu"]:
    for task, images, n in [("shape", shape_dir, n_shape), ("force", force_dir, n_force)]:
        out = tmp / f"pred_{task}_{device}.csv"
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "predict.py", "--task", task, "--images", str(images), "--out", str(out),
                            "--device", device], cwd=folder, capture_output=True, text=True)
        secs = time.perf_counter() - t0
        if r.returncode != 0:
            print(f"[{task}, {device}] FAILED:\n{r.stderr}"); ok = False; continue
        pred = pd.read_csv(out)
        cols_ok = list(pred.columns) == (["filename", "class_id"] if task == "shape" else ["filename", "fx", "fy", "fz"])
        rows_ok = len(pred) == n and pred["filename"].is_unique and not pred["filename"].str.contains("/").any()
        if task == "shape":
            m = pred.merge(ref_shape, on="filename")
            agree = (m["class_id"] == m["pred"]).mean()
            detail = f"same class as the notebook for {agree:.2%} of {len(m)} images"
            ok &= agree == 1.0
        else:
            m = pred.rename(columns={"fx": "out_fx", "fy": "out_fy", "fz": "out_fz"}).merge(ref_force, on="filename")
            diff = np.abs(m[["out_fx", "out_fy", "out_fz"]].to_numpy() - m[["pred_fx", "pred_fy", "pred_fz"]].to_numpy()).max()
            detail = f"largest difference from the notebook: {diff:.2e} N over {len(m)} images"
            ok &= diff < 1e-3
        ok &= cols_ok and rows_ok and len(m) == n
        print(f"[{task}, device {device}] {r.stdout.strip()} | {secs:.1f} s | columns ok: {cols_ok} | "
              f"one row per image: {rows_ok} | {detail}")

shutil.rmtree(tmp)
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
