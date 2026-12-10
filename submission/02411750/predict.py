"""Hidden-test predictions for ELEC70129 Part A (shape classification and contact force regression).

    python predict.py --task shape --images <folder of .jpg> --out preds.csv
    python predict.py --task force --images <folder of .jpg> --out preds.csv

Output CSV columns
    shape : filename, class_id               (0-9, the ids in classes.csv)
    force : filename, fx, fy, fz             (newtons, original scale and sign)

Both tasks use an ImageNet-pretrained ResNet18 fine-tuned on the training split, with the same
preprocessing as in training (02_shape.ipynb and 03_force.ipynb): resize to 120x160, scale to 0-1,
ImageNet mean/std normalisation. Weights and the force standardisation statistics are loaded from
files next to this script. Nothing is downloaded.
  shape_model.pt : ResNet18, 10 outputs, 30 epochs, lr 1e-4, batch 32, weight decay 0.01 (seed 42)
  force_model.pt : ResNet18, 3 outputs, tuned in Task 4: lr 3e-3, batch 64, weight decay 1, 120 epochs (seed 44)
  force_stats.json : training-split mean and std of fx, fy, fz, used to undo the target standardisation
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.transforms import v2 as T

HERE = Path(__file__).resolve().parent
WEIGHTS = {"shape": HERE / "shape_model.pt", "force": HERE / "force_model.pt"}
OUT_DIM = {"shape": 10, "force": 3}
IMG_SIZE = (120, 160)                                             # (height, width), as in training
IMAGENET_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # what the pretrained ResNet18 expects
BATCH = 64

TRANSFORM = T.Compose([
    T.ToImage(),                           # PIL image -> tensor (3, 240, 320)
    T.Resize(IMG_SIZE),                    # -> (3, 120, 160)
    T.ToDtype(torch.float32, scale=True),  # 0-255 -> 0.0-1.0
    T.Normalize(*IMAGENET_NORM),
])


def build_model(task):
    model = models.resnet18(weights=None)                  # architecture only: the trained weights are loaded below
    model.fc = nn.Linear(model.fc.in_features, OUT_DIM[task])
    return model


def pick_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():                  # Apple-silicon GPU
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["shape", "force"], required=True)
    parser.add_argument("--images", type=Path, required=True, help="flat folder of .jpg images")
    parser.add_argument("--out", type=Path, required=True, help="where to write the predictions CSV")
    parser.add_argument("--device", default="auto", help="auto (GPU if available), cuda, mps or cpu")
    args = parser.parse_args()

    device = pick_device(args.device)
    model = build_model(args.task)
    model.load_state_dict(torch.load(WEIGHTS[args.task], map_location="cpu", weights_only=True))
    model.to(device).eval()

    files = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
    if not files:
        raise SystemExit(f"no .jpg images found in {args.images}")

    outputs = []
    with torch.no_grad():
        for i in range(0, len(files), BATCH):
            batch = torch.stack([TRANSFORM(Image.open(p).convert("RGB")) for p in files[i:i + BATCH]])
            outputs.append(model(batch.to(device)).cpu())
    outputs = torch.cat(outputs)

    names = [p.name for p in files]                        # file name only, no directory
    if args.task == "shape":
        preds = pd.DataFrame({"filename": names, "class_id": outputs.argmax(dim=1).numpy()})
    else:
        stats = json.loads((HERE / "force_stats.json").read_text())
        mean = torch.tensor(stats["force_mean"], dtype=torch.float32)
        std = torch.tensor(stats["force_std"], dtype=torch.float32)
        forces = (outputs * std + mean).numpy()            # standardised outputs -> newtons
        preds = pd.DataFrame({"filename": names, "fx": forces[:, 0], "fy": forces[:, 1], "fz": forces[:, 2]})

    preds.to_csv(args.out, index=False)
    print(f"{args.task}: wrote {len(preds)} predictions to {args.out} (device: {device})")


if __name__ == "__main__":
    main()
