"""Train a 2-D U-Net on the Kaggle LGG MRI FLAIR segmentation dataset."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def discover_pairs(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    pairs = []
    for image_path in sorted(root.rglob("*.tif")) + sorted(root.rglob("*.tiff")):
        if image_path.stem.lower().endswith("_mask"):
            continue
        mask_path = image_path.with_name(image_path.stem + "_mask" + image_path.suffix)
        if not mask_path.exists():
            # Some archives use a .tif mask even when the image suffix is .tiff.
            alt_suffix = ".tiff" if image_path.suffix.lower() == ".tif" else ".tif"
            alternate = image_path.with_name(image_path.stem + "_mask" + alt_suffix)
            if alternate.exists():
                mask_path = alternate
            else:
                continue
        patient_id = image_path.parent.name
        pairs.append((str(image_path), str(mask_path), patient_id))
    if not pairs:
        raise RuntimeError(
            f"No image/mask pairs found under {root}. Expected patient folders "
            "containing <slice>.tif and <slice>_mask.tif."
        )
    return pairs


def split_by_patient(pairs, seed: int):
    groups = np.asarray([p[2] for p in pairs])
    indices = np.arange(len(pairs))
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, rest_idx = next(first.split(indices, groups=groups))
    rest_groups = groups[rest_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(second.split(rest_idx, groups=rest_groups))
    train = [pairs[i] for i in train_idx]
    val = [pairs[rest_idx[i]] for i in val_rel]
    test = [pairs[rest_idx[i]] for i in test_rel]
    sets = [set(x[2] for x in part) for part in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "Patient leakage detected"
    return train, val, test


def read_image(path: str) -> np.ndarray:
    arr = np.asarray(tifffile.imread(path))
    if arr.ndim == 3:
        # RGB/RGBA TIFFs: ignore alpha and average color channels.
        if arr.shape[-1] in (3, 4):
            arr = arr[..., :3].astype(np.float32).mean(axis=-1)
        elif arr.shape[0] in (3, 4):
            arr = arr[:3].astype(np.float32).mean(axis=0)
        else:
            arr = arr.squeeze()
    arr = np.squeeze(arr).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D MRI slice, got {arr.shape} from {path}")
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.float32)
    lo, hi = np.percentile(arr[finite], [1, 99])
    arr = np.nan_to_num(arr, nan=float(lo), posinf=float(hi), neginf=float(lo))
    if hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return arr.astype(np.float32)


def read_mask(path: str) -> np.ndarray:
    arr = np.asarray(tifffile.imread(path))
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            arr = arr[..., :3].max(axis=-1)
        elif arr.shape[0] in (3, 4):
            arr = arr[:3].max(axis=0)
        else:
            arr = arr.squeeze()
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got {arr.shape} from {path}")
    return (arr > 0).astype(np.float32)


class LGGMriDataset(Dataset):
    def __init__(self, pairs, image_size=256, augment=False):
        self.pairs = pairs
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path, _ = self.pairs[index]
        image = torch.from_numpy(read_image(image_path))[None, None]
        mask = torch.from_numpy(read_mask(mask_path))[None, None]
        image = F.interpolate(image, size=(self.image_size, self.image_size),
                              mode="bilinear", align_corners=False)[0]
        mask = F.interpolate(mask, size=(self.image_size, self.image_size),
                             mode="nearest")[0]
        if self.augment and random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])
        return image.float(), mask.float()


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dims)
    denom = probs.sum(dims) + targets.sum(dims)
    return 1 - ((2 * intersection + eps) / (denom + eps)).mean()


def segmentation_metrics(logits, targets, threshold=0.5, eps=1e-7):
    pred = torch.sigmoid(logits) >= threshold
    true = targets >= 0.5
    tp = (pred & true).sum().item()
    fp = (pred & ~true).sum().item()
    fn = (~pred & true).sum().item()
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return {"dice": dice, "iou": iou, "precision": precision, "recall": recall}


def run_epoch(model, loader, optimizer, device, scaler, train=True):
    model.train(train)
    total_loss = 0.0
    totals = {"tp": 0, "fp": 0, "fn": 0}
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, masks in tqdm(loader, leave=False):
            images, masks = images.to(device), masks.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = F.binary_cross_entropy_with_logits(logits, masks) + dice_loss(logits, masks)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * images.size(0)
            pred, true = torch.sigmoid(logits) >= 0.5, masks >= 0.5
            totals["tp"] += (pred & true).sum().item()
            totals["fp"] += (pred & ~true).sum().item()
            totals["fn"] += (~pred & true).sum().item()
    eps = 1e-7
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    return {
        "loss": total_loss / max(len(loader.dataset), 1),
        "dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
    }


def save_curves(history, out_dir):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="Validation")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(epochs, [r["val_dice"] for r in history], label="Validation Dice")
    axes[1].set_title("Validation Dice"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "training_curves.png", dpi=160); plt.close(fig)


def save_predictions(model, loader, device, out_path, count=6):
    model.eval()
    rows = []
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            preds = (torch.sigmoid(logits) >= 0.5).cpu().numpy()
            for i in range(images.size(0)):
                rows.append((images[i, 0].numpy(), masks[i, 0].numpy(), preds[i, 0]))
                if len(rows) >= count:
                    break
            if len(rows) >= count:
                break
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    for i, (img, mask, pred) in enumerate(rows):
        for j, (arr, title) in enumerate(((img, "FLAIR MRI"), (mask, "Ground truth"), (pred, "U-Net prediction"))):
            axes[i, j].imshow(arr, cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_title(title); axes[i, j].axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing patient folders")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lgg_unet"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=32)
    args = parser.parse_args()
    if args.image_size % 16 != 0:
        raise ValueError("--image-size must be divisible by 16 for this U-Net")
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    pairs = discover_pairs(args.data_dir)
    train_pairs, val_pairs, test_pairs = split_by_patient(pairs, args.seed)
    for name, part in (("train", train_pairs), ("validation", val_pairs), ("test", test_pairs)):
        print(f"{name}: {len(part)} slices | {len(set(p[2] for p in part))} patients | "
              f"{sum(np.any(read_mask(p[1]) > 0) for p in part)} tumor-positive slices")
    train_loader = DataLoader(LGGMriDataset(train_pairs, args.image_size, True),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(LGGMriDataset(val_pairs, args.image_size), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(LGGMriDataset(test_pairs, args.image_size), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    model = UNet(base=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_dice, bad_epochs = -1.0, 0
    history = []
    checkpoint = args.output_dir / "best_model.pth"
    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(model, train_loader, optimizer, device, scaler, True)
        val_stats = run_epoch(model, val_loader, optimizer, device, scaler, False)
        scheduler.step(val_stats["dice"])
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": train_stats["loss"], "val_loss": val_stats["loss"],
               "train_dice": train_stats["dice"], "val_dice": val_stats["dice"],
               "val_iou": val_stats["iou"], "val_precision": val_stats["precision"],
               "val_recall": val_stats["recall"]}
        history.append(row)
        print("Epoch {}/{} | train loss {:.4f} dice {:.4f} | val loss {:.4f} dice {:.4f} IoU {:.4f}".format(
            epoch, args.epochs, train_stats["loss"], train_stats["dice"],
            val_stats["loss"], val_stats["dice"], val_stats["iou"]))
        if val_stats["dice"] > best_dice:
            best_dice, bad_epochs = val_stats["dice"], 0
            torch.save({"model_state_dict": model.state_dict(), "image_size": args.image_size,
                        "base_channels": args.base_channels, "seed": args.seed,
                        "best_val_dice": best_dice}, checkpoint)
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break
    with (args.output_dir / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader(); writer.writerows(history)
    save_curves(history, args.output_dir)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    test_stats = run_epoch(model, test_loader, optimizer, device, scaler, False)
    report = {"test_metrics": test_stats, "best_validation_dice": best_dice,
              "n_pairs": len(pairs), "n_patients": len(set(p[2] for p in pairs)),
              "split_patient_counts": {k: len(set(p[2] for p in v)) for k, v in
                                       (("train", train_pairs), ("validation", val_pairs), ("test", test_pairs))},
              "seed": args.seed, "image_size": args.image_size}
    (args.output_dir / "test_metrics.json").write_text(json.dumps(report, indent=2))
    save_predictions(model, test_loader, device, args.output_dir / "test_predictions.png")
    print("Test metrics:", json.dumps(test_stats, indent=2))
    print(f"Artifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
