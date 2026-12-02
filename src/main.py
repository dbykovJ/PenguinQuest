import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import PengwinPatches
from net import UNet3D


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def evaluate(model, loader, criterion, device, n_class, measure_time=True):
    model.eval()
    total_loss = 0.0
    confusion = torch.zeros((n_class, n_class), dtype=torch.int64)
    inference_seconds = 0.0
    total_voxels = 0

    # Warm-up one forward pass so initial accelerator setup is not included.
    if measure_time and len(loader):
        warm_images, _ = next(iter(loader))
        _ = model(warm_images.to(device))
        synchronize(device)

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device, dtype=torch.long)

        if measure_time:
            synchronize(device)
            start = time.perf_counter()

        logits = model(images)

        if measure_time:
            synchronize(device)
            inference_seconds += time.perf_counter() - start

        total_loss += criterion(logits, masks).item()
        predictions = logits.argmax(dim=1)

        encoded = masks.reshape(-1) * n_class + predictions.reshape(-1)
        confusion += torch.bincount(
            encoded.cpu(), minlength=n_class * n_class
        ).reshape(n_class, n_class)
        total_voxels += masks.numel()

    if len(loader) == 0:
        raise ValueError("The evaluation dataset is empty.")

    accuracy = confusion.diag().sum().item() / max(total_voxels, 1)
    avg_loss = total_loss / len(loader)

    class_dice = []
    for cls in range(n_class):
        tp = confusion[cls, cls].item()
        fp = confusion[:, cls].sum().item() - tp
        fn = confusion[cls, :].sum().item() - tp
        denominator = 2 * tp + fp + fn
        dice = (2 * tp / denominator) if denominator else float("nan")
        class_dice.append(dice)

    foreground_dice = np.nanmean(class_dice[1:]) if n_class > 1 else float("nan")

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "class_dice": class_dice,
        "foreground_dice": foreground_dice,
        "confusion": confusion,
        "inference_seconds": inference_seconds,
        "seconds_per_patch": inference_seconds / len(loader),
        "num_patches": len(loader),
    }


def print_results(results, n_class, title):
    print(f"\\n{'=' * 16} {title} {'=' * 16}")
    print(f"Cross-entropy loss:       {results['loss']:.4f}")
    print(f"Voxel accuracy:           {results['accuracy']:.4f}")
    print(f"Mean foreground Dice:     {results['foreground_dice']:.4f}")

    print("\\nPer-class Dice:")
    for cls in range(n_class):
        label = "background" if cls == 0 else f"class {cls}"
        print(f"  {label:12s}: {results['class_dice'][cls]:.4f}")

    print("\\nConfusion matrix (rows=true, columns=predicted):")
    print(results["confusion"].numpy())

    print(f"\\nPatches evaluated:        {results['num_patches']}")
    print(f"Total inference time:     {results['inference_seconds']:.3f} s")
    print(f"Average time per patch:   {results['seconds_per_patch']:.4f} s")


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a 3D U-Net in one run."
    )
    parser.add_argument("--data", required=True,
                        help="Training data directory containing *_img.npy and *_lbl.npy files.")
    parser.add_argument("--test-data", default=None,
                        help="Optional separate test directory. If omitted, the validation split is evaluated.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch", type=int, nargs=3, default=(96, 96, 96),
                        metavar=("D", "H", "W"))
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--classes", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--fg-prob", type=float, default=0.7,
                        help="Probability of centering a training patch on foreground.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="best_unet3d.pt")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # Separate dataset instances ensure validation patches are not foreground-biased.
    train_dataset_all = PengwinPatches(
        args.data, patch=tuple(args.patch), fg_prob=args.fg_prob
    )
    val_dataset_all = PengwinPatches(
        args.data, patch=tuple(args.patch), fg_prob=0.0
    )

    dataset_size = len(train_dataset_all)
    if dataset_size < 2:
        raise ValueError(
            f"Need at least 2 volumes for a train/validation split; found {dataset_size}."
        )

    val_size = max(1, int(round(dataset_size * args.val_ratio)))
    train_size = dataset_size - val_size
    if train_size < 1:
        raise ValueError("Training split is empty. Lower --val-ratio or add more volumes.")

    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(dataset_size, generator=generator).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_set = Subset(train_dataset_all, train_indices)
    val_set = Subset(val_dataset_all, val_indices)

    loader_options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, **loader_options
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False, **loader_options
    )

    model = UNet3D(
        in_ch=1, n_class=args.classes, base=args.base
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"Total volumes: {dataset_size}")
    print(f"Training volumes: {train_size} | Validation volumes: {val_size}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    best_val_loss = float("inf")
    output_path = Path(args.output)

    # -------------------- TRAINING --------------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        epoch_start = time.perf_counter()

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()

        train_loss = train_loss_sum / max(len(train_loader), 1)
        val_results = evaluate(
            model, val_loader, criterion, device, args.classes,
            measure_time=False
        )
        epoch_seconds = time.perf_counter() - epoch_start

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_results['loss']:.4f} | "
            f"val foreground Dice: {val_results['foreground_dice']:.4f} | "
            f"time: {epoch_seconds:.1f}s"
        )

        if val_results["loss"] < best_val_loss:
            best_val_loss = val_results["loss"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "base": args.base,
                "classes": args.classes,
                "patch": tuple(args.patch),
                "epoch": epoch,
                "val_loss": best_val_loss,
            }, output_path)
            print(f"  Saved best checkpoint to: {output_path}")

    # -------------------- FINAL TEST --------------------
    print("\\nLoading best checkpoint for final evaluation...")
    checkpoint = torch.load(output_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if args.test_data:
        test_dataset = PengwinPatches(
            args.test_data, patch=tuple(args.patch), fg_prob=0.0
        )
        test_name = "HELD-OUT TEST SET"
    else:
        test_dataset = val_set
        test_name = "VALIDATION SET (used because --test-data was not supplied)"

    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, **loader_options
    )
    test_results = evaluate(
        model, test_loader, criterion, device, args.classes,
        measure_time=True
    )
    print_results(test_results, args.classes, test_name)
    print(f"\\nBest checkpoint: {output_path}")
    print(f"Best epoch: {checkpoint['epoch']}")


if __name__ == "__main__":
    main()



# hausdorff, assd, dice