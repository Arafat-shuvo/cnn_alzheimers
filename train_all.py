"""Sequentially train and test all seven LGG segmentation architectures."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from models import MODEL_NAMES, MODEL_INFO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/seven_models"))
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for model_name in args.models:
        print("\n" + "=" * 76)
        print(f"Training {model_name}: {MODEL_INFO[model_name]}")
        print("=" * 76, flush=True)
        command = [
            sys.executable, "train.py",
            "--data-dir", str(args.data_dir),
            "--output-dir", str(args.output_dir / model_name),
            "--model", model_name, "--encoder", args.encoder,
            "--image-size", str(args.image_size),
            "--batch-size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
            "--num-workers", str(args.num_workers),
            "--patience", str(args.patience),
        ]
        try:
            subprocess.run(command, check=True)
            metrics_path = args.output_dir / model_name / "test_metrics.json"
            metrics = json.loads(metrics_path.read_text())
            summary.append({"model": model_name, "description": MODEL_INFO[model_name],
                            "status": "completed", **metrics["test_metrics"]})
        except subprocess.CalledProcessError as exc:
            summary.append({"model": model_name, "description": MODEL_INFO[model_name],
                            "status": "failed", "error": str(exc)})
            print(f"WARNING: {model_name} failed; continuing with next model.", flush=True)
    summary_path = args.output_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.output_dir / "comparison_summary.csv"
    columns = ["model", "status", "dice", "iou", "precision", "recall", "error"]
    import csv
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in summary:
            writer.writerow({k: row.get(k, "") for k in columns})
    print("\nMODEL COMPARISON")
    for row in summary:
        print(row["model"], row["status"], row.get("dice", ""))
    print(f"Saved: {summary_path} and {csv_path}")


if __name__ == "__main__":
    main()
