"""Evaluate a trained UNet3D (.pt) on the cached PENGWIN volumes.

Outputs (in --out):
  metrics.json            overall + per-class metrics
  per_case.csv            per-case Dice / IoU for every class
  confusion_matrix.png    normalised (recall) + raw voxel counts
  class_metrics.png       precision / recall / Dice / IoU per class
  roc_curves.png          one-vs-rest ROC curves with AUC per class
  dice_boxplot.png        per-case Dice distribution per bone
  examples.png            CT / ground truth / prediction for a few cases

Usage:
  python test_model.py --model best.pt --cache cache --out results
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import random_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from net import UNet3D

CLASSES = ["background", "sacrum", "left hip", "right hip", "femur"]
NC = len(CLASSES)


# ----------------------------------------------------------------- setup
def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path, base, device, trust_pickle):
    """Accepts a state_dict, a checkpoint dict, or (with --trust-pickle) a whole pickled model."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as err:
        if not trust_pickle:
            raise SystemExit(
                f"Could not load {path} as a plain state_dict ({err.__class__.__name__}).\n"
                "If it is a full pickled model or a checkpoint with extra objects and you trust "
                "the file, re-run with --trust-pickle."
            )
        obj = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(obj, torch.nn.Module):
        return obj.to(device).eval()

    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    obj = {k.removeprefix("module."): v for k, v in obj.items()}
    model = UNet3D(in_ch=1, n_class=NC, base=base)
    model.load_state_dict(obj)
    return model.to(device).eval()


def select_cases(cache, val_frac, seed, max_cases):
    files = sorted(Path(cache).glob("*_img.npy"))
    if not files:
        raise SystemExit(f"No *_img.npy files found in {cache}")
    if val_frac > 0:  # reproduces torch random_split(ds, [n-n_val, n_val], Generator().manual_seed(seed))
        n_val = int(val_frac * len(files))
        subsets = random_split(list(range(len(files))), [len(files) - n_val, n_val],
                               generator=torch.Generator().manual_seed(seed))
        files = [files[i] for i in subsets[1].indices]
    return files[:max_cases] if max_cases else files


# ------------------------------------------------------------- inference
@torch.inference_mode()
def predict_volume(model, vol, patch, overlap, device, bs):
    """Sliding-window inference; averages softmax probabilities over overlapping patches."""
    D, H, W = vol.shape
    pad = [(0, max(0, p - s)) for p, s in zip(patch, vol.shape)]
    vol = np.pad(vol, pad)
    shape = vol.shape

    def starts(n, p):
        step = max(1, int(p * (1 - overlap)))
        s = list(range(0, n - p + 1, step))
        if s[-1] != n - p:
            s.append(n - p)
        return s

    coords = [(d, h, w) for d in starts(shape[0], patch[0])
              for h in starts(shape[1], patch[1])
              for w in starts(shape[2], patch[2])]
    probs = torch.zeros((NC, *shape))
    count = torch.zeros(shape)
    pd, ph, pw = patch
    for i in range(0, len(coords), bs):
        chunk = coords[i:i + bs]
        inp = torch.stack([torch.from_numpy(vol[d:d + pd, h:h + ph, w:w + pw].astype(np.float32))
                           for d, h, w in chunk])[:, None].to(device)
        out = torch.softmax(model(inp), dim=1).cpu()
        for (d, h, w), p in zip(chunk, out):
            probs[:, d:d + pd, h:h + ph, w:w + pw] += p
            count[d:d + pd, h:h + ph, w:w + pw] += 1
    probs /= count
    pred = probs.argmax(0).numpy().astype(np.uint8)
    return pred[:D, :H, :W], probs[:, :D, :H, :W]


# --------------------------------------------------------------- metrics
def confusion(y_true, y_pred):
    idx = y_true.ravel().astype(np.int64) * NC + y_pred.ravel().astype(np.int64)
    return np.bincount(idx, minlength=NC * NC).reshape(NC, NC)  # rows = truth, cols = prediction


def safe_div(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def class_metrics(cm):
    """One-vs-rest metrics per class from the pooled confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fp - fn
    recall = safe_div(tp, tp + fn)           # = sensitivity
    specificity = safe_div(tn, tn + fp)
    return {
        "precision": safe_div(tp, tp + fp),
        "recall": recall,
        "specificity": specificity,
        "accuracy": safe_div(tp + tn, cm.sum()),            # one-vs-rest accuracy
        "balanced_accuracy": (recall + specificity) / 2,    # one-vs-rest balanced accuracy
        "dice": safe_div(2 * tp, 2 * tp + fp + fn),
        "iou": safe_div(tp, tp + fp + fn),
        "support_voxels": cm.sum(1),
    }


# ------------------------------------------------------------------- AUC
# Exact ROC/AUC without storing every voxel: for each class (one-vs-rest) we accumulate
# histograms of the model's score for positive and negative voxels, in logit space so that
# very confident predictions (p ~ 0.9999) are not lumped into one bin.
NB = 3200
LOGIT_CLIP = 16.0


def logit_bins(probs):
    p = probs.clamp(1e-7, 1 - 1e-7)
    z = torch.log(p / (1 - p)).clamp(-LOGIT_CLIP, LOGIT_CLIP)
    return ((z + LOGIT_CLIP) / (2 * LOGIT_CLIP) * (NB - 1)).round().long().numpy()


def update_hist(hpos, hneg, probs, y):
    bins = logit_bins(probs)
    for c in range(NC):
        is_c = y == c
        hpos[c] += np.bincount(bins[c][is_c], minlength=NB)
        hneg[c] += np.bincount(bins[c][~is_c], minlength=NB)


def roc_from_hist(hp, hn):
    P, N = hp.sum(), hn.sum()
    if P == 0 or N == 0:
        return None, None, np.nan
    tpr = np.concatenate([[0], np.cumsum(hp[::-1]) / P])   # sweep threshold high -> low
    fpr = np.concatenate([[0], np.cumsum(hn[::-1]) / N])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return fpr, tpr, float(trapezoid(tpr, fpr))


def summarise(cm, aucs):
    m = class_metrics(cm)
    m["auc"] = np.asarray(aucs, dtype=np.float64)
    fg = slice(1, None)  # foreground = bones only
    return {
        "voxel_accuracy": float(np.diag(cm).sum() / cm.sum()),
        "balanced_accuracy": float(np.nanmean(m["recall"])),   # mean recall over all 5 classes
        "macro_ovr_accuracy_fg": float(np.nanmean(m["accuracy"][fg])),
        "macro_ovr_balanced_accuracy_fg": float(np.nanmean(m["balanced_accuracy"][fg])),
        "macro_precision_fg": float(np.nanmean(m["precision"][fg])),
        "macro_recall_fg": float(np.nanmean(m["recall"][fg])),
        "macro_specificity_fg": float(np.nanmean(m["specificity"][fg])),
        "macro_f1_dice_fg": float(np.nanmean(m["dice"][fg])),
        "mean_iou_fg": float(np.nanmean(m["iou"][fg])),
        "macro_auc_fg": float(np.nanmean(m["auc"][fg])),
        "macro_auc_all": float(np.nanmean(m["auc"])),
        "per_class": {c: {k: (None if np.isnan(v[i]) else float(v[i])) for k, v in m.items()}
                      for i, c in enumerate(CLASSES)},
    }


# ----------------------------------------------------------------- plots
def plot_confusion(cm, path):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, data, title, fmt in [
        (axes[0], norm, "Normalised by true class (row = recall)", lambda i, j: f"{norm[i, j]:.1%}"),
        (axes[1], np.log10(cm + 1), "Raw voxel counts (colour = log10)", lambda i, j: f"{cm[i, j]:,}"),
    ]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(NC), CLASSES, rotation=35, ha="right")
        ax.set_yticks(range(NC), CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        thr = data.max() / 2
        for i in range(NC):
            for j in range(NC):
                ax.text(j, i, fmt(i, j), ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > thr else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_metrics(m, path):
    names = ["precision", "recall", "dice", "iou"]
    x = np.arange(NC)
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k, n in enumerate(names):
        vals = np.nan_to_num(m[n])
        bars = ax.bar(x + (k - 1.5) * w, vals, w, label=n.capitalize() if n != "iou" else "IoU")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Per-class performance (all test voxels pooled)")
    ax.legend(ncol=4, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(rocs, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, logx in zip(axes, (False, True)):
        for c, (fpr, tpr, auc) in enumerate(rocs):
            if fpr is None:
                continue
            ax.plot(fpr, tpr, label=f"{CLASSES[c]} (AUC={auc:.4f})")
        if not logx:
            ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
        ax.set_xlabel("False positive rate" + (" (log scale)" if logx else ""))
        ax.set_ylabel("True positive rate")
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(1e-5, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.set_title("One-vs-rest ROC" + (" (zoom on low FPR)" if logx else ""))
        ax.legend(loc="lower right" if not logx else "lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dice_box(per_case_dice, path):
    data = [per_case_dice[:, c][~np.isnan(per_case_dice[:, c])] for c in range(1, NC)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.boxplot(data, tick_labels=CLASSES[1:], showmeans=True)
    for i, d in enumerate(data, start=1):
        ax.scatter(np.random.normal(i, 0.04, len(d)), d, s=10, alpha=0.4)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Dice per case")
    ax.set_title(f"Per-case Dice distribution (n={len(per_case_dice)} cases)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(examples, path):
    cmap = ListedColormap([(0, 0, 0, 0), "tab:red", "tab:blue", "tab:green", "tab:orange"])
    n = len(examples)
    fig, axes = plt.subplots(3, n, figsize=(3.6 * n, 10), squeeze=False)
    for j, (name, x, y, p) in enumerate(examples):
        z = int(np.argmax((y > 0).sum((1, 2))))
        for i, (img, ttl) in enumerate([(None, "CT"), (y, "Ground truth"), (p, "Prediction")]):
            ax = axes[i, j]
            ax.imshow(x[z], cmap="gray", vmin=0, vmax=1)
            if img is not None:
                ax.imshow(img[z], cmap=cmap, vmin=0, vmax=4, alpha=0.6, interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"{ttl}\n{name} (axial z={z})" if i == 0 else ttl, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["tab:red", "tab:blue", "tab:green", "tab:orange"]]
    fig.legend(handles, CLASSES[1:], loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the .pt file")
    ap.add_argument("--cache", default="cache", help="folder with *_img.npy / *_lbl.npy from preprocess.py")
    ap.add_argument("--out", default="results")
    ap.add_argument("--base", type=int, default=16, help="UNet3D base width used in training")
    ap.add_argument("--patch", type=int, default=96, help="cubic patch size for sliding window")
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--bs", type=int, default=2, help="patches per forward pass")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--val-frac", type=float, default=0.2,
                    help="fraction held out (same seed as training split); 0 = evaluate ALL cases")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-cases", type=int, default=0, help="evaluate only the first N cases (quick check)")
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--trust-pickle", action="store_true",
                    help="allow loading full pickled models/checkpoints (only for files you trust)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(a.device)
    model = load_model(a.model, a.base, device, a.trust_pickle)
    files = select_cases(a.cache, a.val_frac, a.seed, a.max_cases)
    patch = (a.patch,) * 3
    print(f"device={device}  cases={len(files)}  patch={a.patch}  overlap={a.overlap}")

    cm_total = np.zeros((NC, NC), np.int64)
    hpos = np.zeros((NC, NB), np.int64)
    hneg = np.zeros((NC, NB), np.int64)
    rows, per_dice, examples = [], [], []
    for k, f in enumerate(files, 1):
        name = f.name.replace("_img.npy", "")
        x = np.load(f).astype(np.float32)
        y = np.load(str(f).replace("_img", "_lbl"))
        p, probs = predict_volume(model, x, patch, a.overlap, device, a.bs)
        cm = confusion(y, p)
        cm_total += cm
        update_hist(hpos, hneg, probs, y)
        m = class_metrics(cm)
        per_dice.append(m["dice"])
        rows.append([name] + [f"{v:.4f}" for v in m["dice"]] + [f"{v:.4f}" for v in m["iou"]])
        if len(examples) < a.n_examples:
            examples.append((name, x, y, p))
        fg_dice = np.nanmean(m["dice"][1:])
        print(f"[{k}/{len(files)}] {name}: acc={np.diag(cm).sum() / cm.sum():.4f}  mean fg Dice={fg_dice:.4f}")

    # ---- save everything
    rocs = [roc_from_hist(hpos[c], hneg[c]) for c in range(NC)]
    aucs = [r[2] for r in rocs]
    summary = summarise(cm_total, aucs)
    summary.update({"n_cases": len(files), "model": str(a.model),
                    "confusion_matrix": cm_total.tolist(), "classes": CLASSES})
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    with open(out / "per_case.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["case"] + [f"dice_{c}" for c in CLASSES] + [f"iou_{c}" for c in CLASSES])
        wr.writerows(rows)

    m = class_metrics(cm_total)
    plot_confusion(cm_total, out / "confusion_matrix.png")
    plot_class_metrics(m, out / "class_metrics.png")
    plot_roc(rocs, out / "roc_curves.png")
    plot_dice_box(np.array(per_dice), out / "dice_boxplot.png")
    plot_examples(examples, out / "examples.png")

    # ---- console report
    print("\n" + "=" * 104)
    print(f"{'class':<12}{'precision':>10}{'recall':>8}{'specif.':>9}{'dice/F1':>9}{'IoU':>8}"
          f"{'acc(OvR)':>10}{'bal.acc':>9}{'AUC':>9}{'voxels':>13}")
    for i, c in enumerate(CLASSES):
        print(f"{c:<12}{m['precision'][i]:>10.4f}{m['recall'][i]:>8.4f}{m['specificity'][i]:>9.4f}"
              f"{m['dice'][i]:>9.4f}{m['iou'][i]:>8.4f}{m['accuracy'][i]:>10.4f}"
              f"{m['balanced_accuracy'][i]:>9.4f}{aucs[i]:>9.4f}{int(m['support_voxels'][i]):>13,}")
    print("-" * 104)
    print(f"voxel accuracy (5-class)        : {summary['voxel_accuracy']:.4f}  (inflated by background)")
    print(f"balanced accuracy (5-class)     : {summary['balanced_accuracy']:.4f}  (mean recall over all classes)")
    print(f"macro OvR accuracy (fg)         : {summary['macro_ovr_accuracy_fg']:.4f}")
    print(f"macro OvR balanced accuracy (fg): {summary['macro_ovr_balanced_accuracy_fg']:.4f}")
    print(f"macro AUC (fg bones)            : {summary['macro_auc_fg']:.4f}")
    print(f"macro AUC (all 5 classes)       : {summary['macro_auc_all']:.4f}")
    print(f"macro precision (fg)            : {summary['macro_precision_fg']:.4f}")
    print(f"macro recall (fg)               : {summary['macro_recall_fg']:.4f}")
    print(f"macro specificity (fg)          : {summary['macro_specificity_fg']:.4f}")
    print(f"macro Dice/F1 (fg)              : {summary['macro_f1_dice_fg']:.4f}")
    print(f"mean IoU (fg)                   : {summary['mean_iou_fg']:.4f}")
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()