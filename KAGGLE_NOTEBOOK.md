# Kaggle Notebook — Seven LGG MRI Segmentation Models

Open the [Kaggle LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation), create a notebook, attach the dataset input, and enable GPU.

## Cell 1 — Clone and install

```python
!git clone https://github.com/Arafat-shuvo/cnn_alzheimers.git
%cd cnn_alzheimers
!pip install -q -r requirements.txt
```

## Cell 2 — Discover dataset root

```python
from pathlib import Path
candidates = list(Path("/kaggle/input").glob("*/kaggle_3m"))
for path in candidates:
    print(path)
assert candidates, "Attach the Kaggle LGG MRI Segmentation dataset first."
DATA_DIR = str(candidates[0])
```

## Cell 3 — Confirm GPU

```python
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

## Cell 4 — Run all seven architectures

```python
!python train_all.py \
  --data-dir "$DATA_DIR" \
  --output-dir /kaggle/working/lgg_seven_model_benchmark \
  --image-size 256 \
  --batch-size 8 \
  --epochs 40 \
  --seed 42
```

For a smoke test only, use `--epochs 2 --batch-size 2`. Do not report smoke-test metrics as final benchmark results.

## Cell 5 — Read comparison table

```python
import pandas as pd
from IPython.display import display
summary = pd.read_csv("/kaggle/working/lgg_seven_model_benchmark/comparison_summary.csv")
display(summary)
```

## Cell 6 — Visualize each model's test predictions

```python
from IPython.display import display, Image
root = Path("/kaggle/working/lgg_seven_model_benchmark")
for name in ["unet", "unetplusplus", "attention_unet", "deeplabv3plus", "fpn", "pspnet", "manet"]:
    plot = root / name / "test_predictions.png"
    if plot.exists():
        print(name)
        display(Image(filename=str(plot)))
```

## Cell 7 — Preserve artifacts

Kaggle exposes files in `/kaggle/working` through the notebook Output panel. Preserve each model's `best_model.pth`, `test_metrics.json`, `history.csv`, plots, and the comparison CSV/JSON.

All seven models use the same [Kaggle LGG MRI dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation); this repository does not claim to host seven separate published Kaggle notebooks. The code runs all seven architectures inside your Kaggle notebook session.
