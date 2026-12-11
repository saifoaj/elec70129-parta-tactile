"""Build the Canvas zip: submission/DL_Coursework_<Name>_<CID>.zip with the report PDF, code/ and the model folder.

Run from the PartA folder:
    python tools/make_zip.py --name <YourName> --pdf <path to report.pdf>
    python tools/make_zip.py --name <YourName> --dry-run      (lists what would go in, writes nothing)

Layout (coursework handbook, section 9.1):
    DL_Coursework_<Name>_<CID>.pdf
    code/        notebooks, requirements.txt, README.md, splits/, results/, figures/, tools/
    <CID>/       predict.py, requirements.txt, force_stats.json, shape_model.pt, force_model.pt
"""
import argparse
import hashlib
import zipfile
from pathlib import Path

CID = "02411750"
ROOT = Path(__file__).resolve().parent.parent
CODE_FILES = ["01_data.ipynb", "02_shape.ipynb", "03_force.ipynb", "requirements.txt", "README.md"]
CODE_DIRS = ["splits", "results", "figures", "tools"]
MODEL_DIR = ROOT / "submission" / CID
EXAMPLE_DIR = ROOT / "data" / "Tactile_DL_2027" / "example_submission"
SKIP = {".DS_Store", "__pycache__", ".ipynb_checkpoints"}


def files_under(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file() and not SKIP.intersection(p.parts))


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def plan(name, pdf):
    """Return a list of (source path, name inside the zip)."""
    items = []
    if pdf is not None:
        items.append((pdf, f"DL_Coursework_{name}_{CID}.pdf"))
    for f in CODE_FILES:
        items.append((ROOT / f, f"code/{f}"))
    for d in CODE_DIRS:
        items += [(p, f"code/{p.relative_to(ROOT).as_posix()}") for p in files_under(ROOT / d)]
    items += [(p, f"{CID}/{p.relative_to(MODEL_DIR).as_posix()}") for p in files_under(MODEL_DIR)]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="your name as it goes in the file name, e.g. FirstnameLastname")
    ap.add_argument("--pdf", type=Path, help="the report PDF")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.dry_run and args.pdf is None:
        ap.error("--pdf is required unless --dry-run")

    items = plan(args.name, args.pdf)
    missing = [str(src) for src, _ in items if not src.is_file()]
    if missing:
        raise SystemExit("missing files:\n  " + "\n  ".join(missing))

    # Checks from the handbook before anything is written
    model_mb = sum(src.stat().st_size for src, arc in items if arc.startswith(CID + "/")) / 1e6
    stray_weights = [arc for _, arc in items if arc.endswith((".pt", ".pth")) and not arc.startswith(CID + "/")]
    example_md5 = {md5(p) for p in EXAMPLE_DIR.glob("*.pt")} if EXAMPLE_DIR.is_dir() else set()
    example_copies = [arc for src, arc in items if arc.endswith(".pt") and md5(src) in example_md5]
    print(f"{len(items)} files; model folder {model_mb:.1f} MB (limit 200 MB)")
    for d in [f"code/{d}/" for d in CODE_DIRS] + [CID + "/"]:
        n = sum(arc.startswith(d) for _, arc in items)
        print(f"  {d:<16} {n} files")
    assert model_mb < 200, "model folder is over 200 MB"
    assert not stray_weights, f"weights outside the model folder: {stray_weights}"
    assert not example_copies, f"these are the example checkpoints: {example_copies}"

    out = ROOT / "submission" / f"DL_Coursework_{args.name}_{CID}.zip"
    if args.dry_run:
        print(f"dry run: would write {out.relative_to(ROOT)}")
        return

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for src, arc in items:
            z.write(src, arcname=arc)

    # Read every file back and compare it with its source
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None, "zip is corrupt"
        names = z.namelist()
        assert len(names) == len(items) and len(set(names)) == len(names), "file count mismatch"
        for src, arc in items:
            assert z.read(arc) == src.read_bytes(), f"{arc} differs from {src}"
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB); every file read back and matches its source")
    print(f"Next: unzip it somewhere else and run  .venv/bin/python tools/check_predict.py <that folder>/{CID} 42 44")


if __name__ == "__main__":
    main()
