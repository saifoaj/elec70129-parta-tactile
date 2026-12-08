import sys, pandas as pd, numpy as np
from pathlib import Path
a, b = Path(sys.argv[1]) / "results", Path(sys.argv[2]) / "results"
TIME = {"seconds", "train_time_s", "wall_hours", "time_s", "ms", "seconds_mean"}
fa, fb = {p.name for p in a.glob("*.csv")}, {p.name for p in b.glob("*.csv")}
print(f"only in {a.parent.name}:", sorted(fa - fb)); print(f"only in {b.parent.name}:", sorted(fb - fa))
same = diff = 0
for n in sorted(fa & fb):
    x, y = pd.read_csv(a / n), pd.read_csv(b / n)
    drop = [c for c in x.columns if c in TIME or "time" in c.lower() or c.endswith("_ms") or c.startswith("ms_")]
    x, y = x.drop(columns=drop, errors="ignore"), y.drop(columns=[c for c in drop if c in y], errors="ignore")
    ok = list(x.columns) == list(y.columns) and x.shape == y.shape
    if ok:
        for c in x.columns:
            if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
                ok &= np.allclose(x[c].to_numpy(float), y[c].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)
            else:
                ok &= (x[c].astype(str).to_numpy() == y[c].astype(str).to_numpy()).all()
    if ok: same += 1
    else:
        diff += 1; print("DIFF", n, x.shape, y.shape, list(x.columns)[:8], list(y.columns)[:8])
print(f"{same} identical, {diff} different (timing columns ignored)")
