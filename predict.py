"""Run a trained U-Net on one FLAIR MRI TIFF slice and save a binary PNG mask."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.nn.functional as F

from train import read_image
from models import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predicted_mask.png"))
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    size = int(state["image_size"])
    model = build_model(state.get("model_name", "unet"), encoder=state.get("encoder", "resnet34")).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    image = read_image(str(args.image))
    tensor = torch.from_numpy(image)[None, None]
    resized = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False).to(device)
    with torch.no_grad():
        probability = torch.sigmoid(model(resized))[0, 0].cpu().numpy()
    mask = (probability >= args.threshold).astype(np.uint8) * 255
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(args.output.with_suffix(".tif")), mask)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image, cmap="gray"); axes[0].set_title("Input FLAIR")
    axes[1].imshow(probability, cmap="viridis", vmin=0, vmax=1); axes[1].set_title("Tumor probability")
    axes[2].imshow(mask, cmap="gray", vmin=0, vmax=255); axes[2].set_title("Binary mask")
    for ax in axes: ax.axis("off")
    fig.tight_layout(); fig.savefig(args.output, dpi=160); plt.close(fig)
    print(f"Saved mask: {args.output.with_suffix('.tif')}")
    print(f"Saved visualization: {args.output}")


if __name__ == "__main__":
    main()
