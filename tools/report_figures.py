"""Three report figures drawn from files that already exist; nothing is trained or re-evaluated.

Run from the PartA folder:  .venv/bin/python tools/report_figures.py
Writes figures/report_data_overview, figures/report_confusion_test and figures/report_tuning_val (.pdf and .png).

- report_data_overview: one training image per shape class (the first of the 3 drawn per class in
  01_data section 4.2), the number of images per class (all 2,000 shape images, from
  splits/shape_split.csv), the press and shear image of one training contact, and the tangential force
  of all 2,000 force images (press and shear separately), from splits/force_split.csv.
- report_confusion_test: the four test confusion matrices of 02_shape section 9 (3 seeds summed),
  redrawn to fit one IEEE column, from results/<model>_test_predictions.csv.
- report_tuning_val: the Task 4 search on validation, from results/tuning_<model>_stage1_summary.csv
  and results/tuning_<model>_stage2_summary.csv (mean of 3 seeds, as chosen in 03_force section 7).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from PIL import Image

RESULTS, FIGS, SPLITS = Path("results"), Path("figures"), Path("splits")
SHAPE_DIR = Path("data/Tactile_DL_2027/shape_classification")
FORCE_DIR = Path("data/Tactile_DL_2027/force_regression")

INK, GRID = "#191919", "#e7e7e7"          # same plot style as the notebooks
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.titlesize": 7})
STYLE = {"smallcnn":         ("SmallCNN",                   "#257de0", "o"),
         "smallresnet":      ("SmallResNet",                "#f47230", "s"),
         "resnet18":         ("ResNet18 (pretrained)",      "#00b894", "^"),
         "mobilenetv3_bn01": ("MobileNetV3-S (pretrained)", "#f2a600", "D")}
PRESS, SHEAR = "#257de0", "#f47230"      # the press / shear colours of 01_data
EXAMPLE_CONTACT = 699                    # a training contact near the middle of the marker grid


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGS / f"{name}.pdf")


def tidy(ax):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def data_overview():
    shape = pd.read_csv(SPLITS / "shape_split.csv")
    force = pd.read_csv(SPLITS / "force_split.csv")
    classes = shape[["class_id", "class_name"]].drop_duplicates().sort_values("class_id")
    W, H = 7.16, 1.95
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])      # position in inches
    label = lambda x, y, text: fig.text(x / W, y / H, text, fontsize=7, color=INK, weight="bold", va="bottom")

    tw, th, gap = 0.6, 0.45, 0.035                        # (a) 2 x 5 tiles, 320 x 240 images
    label(0.0, 1.78, "(a) One training image per shape class")
    for k, (cid, name) in enumerate(zip(classes["class_id"], classes["class_name"])):
        f = shape[shape["class_id"] == cid].sample(3, random_state=0)["filename"].iloc[0]   # as in 01_data 4.2
        ax = box(k % 5 * (tw + gap), 1.02 if k < 5 else 0.30, tw, th)
        ax.imshow(Image.open(SHAPE_DIR / f)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name.replace("_", " "), pad=1.5, fontsize=6.5)

    xb = 5 * (tw + gap) + 0.36                            # (b) images per class, all 2,000 shape images
    ax = box(xb, 0.33, 0.72, 1.33)
    label(xb - 0.33, 1.78, "(b) Images per class")
    counts = shape.groupby("class_id").size().reindex(classes["class_id"])
    ax.bar(counts.index, counts.values, width=0.7, color=PRESS)
    ax.set(ylim=(0, 220), xlabel="class id", ylabel="images")
    ax.set_xticks(range(10)); ax.set_yticks([0, 200])
    ax.tick_params(axis="x", labelsize=5.5, length=0, pad=1.5)
    ax.xaxis.labelpad = 1; ax.yaxis.labelpad = 0
    tidy(ax); ax.grid(axis="x", visible=False)

    pw, ph = 0.86, 0.645                                  # (c) press and shear image of one contact
    x0 = xb + 0.72 + 0.2
    label(x0, 1.78, f"(c) Contact {EXAMPLE_CONTACT}")
    rows = force[force["contact_id"] == EXAMPLE_CONTACT].sort_values("is_shear")
    for (_, r), y in zip(rows.iterrows(), [0.93, 0.1]):
        ax = box(x0, y + 0.02, pw, ph)
        ax.imshow(Image.open(FORCE_DIR / r["filename"])); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("shear" if r["is_shear"] else "press", pad=1.5, fontsize=6.5)

    x1 = x0 + pw + 0.45                                   # (d) tangential force of all 2,000 force images
    ax = box(x1, 0.33, W - x1 - 0.02, 1.38)
    label(x1 - 0.35, 1.78, "(d) Tangential force")
    for shear, colour, name in [(1, SHEAR, "shear"), (0, PRESS, "press")]:   # press drawn last, on top
        d = force[force["is_shear"] == shear]
        ax.scatter(d["fx"], d["fy"], s=2.0, color=colour, alpha=0.5, linewidths=0, label=f"{name} ({len(d):,})")
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), xlabel="fx (N)", ylabel="fy (N)")
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.xaxis.labelpad = 1; ax.yaxis.labelpad = 0
    tidy(ax)
    handles, names = ax.get_legend_handles_labels()
    leg = ax.legend(handles[::-1], names[::-1], loc="upper left", fontsize=5.5, handletextpad=0.05,
                    borderaxespad=0.15, borderpad=0.25, markerscale=3, framealpha=0.85, edgecolor="none")
    for h in leg.legend_handles:
        h.set_alpha(1)
    save(fig, "report_data_overview")


def confusion_test():
    names = list(STYLE)
    classes = (pd.read_csv(SPLITS / "shape_split.csv")[["class_id", "class_name"]].drop_duplicates()
               .sort_values("class_id")["class_name"].str.replace("_", " ").tolist())
    cms = {}
    for n in names:
        p = pd.read_csv(RESULTS / f"{n}_test_predictions.csv")         # 3 seeds x 400 test images
        cm = np.zeros((10, 10), int)
        np.add.at(cm, (p["true"].to_numpy(), p["pred"].to_numpy()), 1)
        cms[n] = cm
    max_err = max(max(1, (cm - np.diag(np.diag(cm))).max()) for cm in cms.values())   # one colour scale
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.4), sharex=True, sharey=True)
    for ax, n in zip(axes.flat, names):
        cm = cms[n]; errors = cm.copy(); np.fill_diagonal(errors, 0)
        ax.imshow(errors, cmap="Blues", vmin=0, vmax=max_err)
        for i in range(10):
            for j in range(10):
                if i == j:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=3.6, color="0.55")
                elif cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=5.5, weight="bold",
                            color="white" if cm[i, j] > max_err / 2 else INK)
        n_err = errors.sum()
        ax.set_title(f"{STYLE[n][0].split(' (')[0]}: {n_err} error{'s' if n_err != 1 else ''}", pad=2, fontsize=6.5)
        ax.set_xticks(range(10), classes, rotation=90, fontsize=5)
        ax.set_yticks(range(10), classes, fontsize=5)
        ax.tick_params(length=1.5, pad=1)
    for ax in axes[1]:
        ax.set_xlabel("Predicted class", fontsize=6)
    for ax in axes[:, 0]:
        ax.set_ylabel("True class", fontsize=6)
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.2)
    save(fig, "report_confusion_test")


def tuning_val():
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.9), gridspec_kw={"width_ratios": [1.05, 1.35, 1.0, 1.0]})
    for ax, name in zip(axes[:2], ["smallresnet", "resnet18"]):
        s1 = pd.read_csv(RESULTS / f"tuning_{name}_stage1_summary.csv")
        best = s1.iloc[s1["val_loss_mean"].idxmin()]
        g = s1[s1["bs"] == best["bs"]].pivot(index="wd", columns="lr", values="val_loss_mean").sort_index()
        norm = LogNorm(vmin=g.values.min(), vmax=g.values.max())
        ax.imshow(g.values, cmap="Blues_r", norm=norm, aspect="auto")      # darker = lower val loss
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                v = g.values[i, j]
                ax.text(j, i, f"{v:.3f}" if v < 0.1 else f"{v:.2f}", ha="center", va="center", fontsize=4.6,
                        color="white" if norm(v) < 0.35 else INK)
        bi, bj = list(g.index).index(best["wd"]), list(g.columns).index(best["lr"])
        ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec="#c0392b", lw=1.4))
        ax.set_xticks(range(g.shape[1]), [f"{v:g}" for v in g.columns], rotation=45, fontsize=5.5)
        ax.set_yticks(range(g.shape[0]), [f"{v:g}" for v in g.index], fontsize=5.5)
        ax.tick_params(length=1.5, pad=1)
        ax.set(xlabel="Learning rate", ylabel="Weight decay")
        tag = "(a)" if name == "smallresnet" else "(b)"
        ax.set_title(f"{tag} {STYLE[name][0].split(' (')[0]}, batch {int(best['bs'])}, 60 epochs", fontsize=6.5)

    ax = axes[2]                                         # (c) best setting per batch size
    for name in ["smallresnet", "resnet18"]:
        s1 = pd.read_csv(RESULTS / f"tuning_{name}_stage1_summary.csv")
        b = s1.loc[s1.groupby("bs")["val_loss_mean"].idxmin()].sort_values("bs")
        label, colour, marker = STYLE[name]
        ax.errorbar(b["bs"], b["val_loss_mean"], yerr=b["val_loss_std"], color=colour, marker=marker, ms=3.5,
                    lw=1.2, capsize=2, mec="white", mew=0.5, label=label.split(" (")[0])
    ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16, 32, 64, 128], ["4", "8", "16", "32", "64", "128"])
    ax.set(xlabel="Batch size", ylabel="Val loss (standardised MSE)")
    ax.set_title("(c) Best lr and wd per batch size", fontsize=6.5)
    tidy(ax); ax.legend(frameon=False, fontsize=5.5, loc="upper left", handlelength=1.4, borderaxespad=0.2)

    ax = axes[3]                                         # (d) stage 2: number of epochs at the stage-1 winner
    for name in ["smallresnet", "resnet18"]:
        s2 = pd.read_csv(RESULTS / f"tuning_{name}_stage2_summary.csv").sort_values("epochs")
        label, colour, marker = STYLE[name]
        ax.errorbar(s2["epochs"], s2["val_loss_mean"], yerr=s2["val_loss_std"], color=colour, marker=marker,
                    ms=3.5, lw=1.2, capsize=2, mec="white", mew=0.5, label=label.split(" (")[0])
    ax.set(xlabel="Epochs", ylabel="Val loss (standardised MSE)", xticks=[30, 60, 90, 120, 150])
    ax.set_title("(d) Epochs at the stage-1 winner", fontsize=6.5)
    tidy(ax)
    fig.tight_layout(pad=0.2, w_pad=0.8)
    save(fig, "report_tuning_val")


if __name__ == "__main__":
    data_overview()
    confusion_test()
    tuning_val()
