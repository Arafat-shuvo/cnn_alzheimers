# Kaggle Notebook Run Guide

This is a cell-by-cell run recipe for Kaggle. It deliberately keeps the dataset in Kaggle's read-only input mount and writes all generated artifacts to `/kaggle/working`.

## 1. Enable GPU and attach the dataset

In Notebook settings select **GPU**. Click **Add Input**, search for **LGG MRI Segmentation** by mateuszbuda, and attach it.

## 2. Clone the repository

```python
!git clone https://github.com/Arafat-shuvo/cnn_alzheimers.git
%cd cnn_alzheimers
!pip install -q -r requirements.txt
```

## 3. Verify the actual mount path

```python
from pathlib import Path
for p in Path("/kaggle/input").glob("*"):
    print(p)
    if (p / "kaggle_3m").exists():
        print("Dataset root:", p / "kaggle_3m")
```

The default Kaggle slug is usually `/kaggle/input/lgg-mri-segmentation/kaggle_3m`. If yours differs, use the discovered path below.

## 4. Inspect the TIFF pairs

```python
from pathlib import Path
DATA_DIR = Path("/kaggle/input/lgg-mri-segmentation/kaggle_3m")
images = [p for p in DATA_DIR.rglob("*.tif") if not p.stem.endswith("_mask")]
print("MRI slices:", len(images))
print("Example:", images[0] if images else "No TIFFs found")
```

## 5. Train

```python
!python train.py \
  --data-dir "$DATA_DIR" \
  --output-dir /kaggle/working/lgg_unet_run \
  --image-size 256 \
  --batch-size 16 \
  --epochs 40 \
  --seed 42
```

If shell expansion of the Python variable is unavailable in your notebook, pass the literal path string to `--data-dir`. For limited GPU memory, lower batch size to 8 or 4. For a faster smoke test, use `--epochs 2 --batch-size 4` first.

## 6. Review results

```python
import json
from IPython.display import display, Image
with open("/kaggle/working/lgg_unet_run/test_metrics.json") as f:
    print(json.load(f))
display(Image("/kaggle/working/lgg_unet_run/training_curves.png"))
display(Image("/kaggle/working/lgg_unet_run/test_predictions.png"))
```

## 7. Predict a single scan

```python
!python predict.py \
  --checkpoint /kaggle/working/lgg_unet_run/best_model.pth \
  --image /kaggle/input/lgg-mri-segmentation/kaggle_3m/TCGA_xxx/TCGA_xxx_1.tif \
  --output /kaggle/working/prediction.png
```

Replace the example image path with a real TIFF path found in your attached dataset.

## 8. Download artifacts

The files under `/kaggle/working/lgg_unet_run` appear in the notebook's Output section. Save the checkpoint, metrics JSON, CSV history and plots.

**Important:** This guide does not contain precomputed results. Actual metrics are generated only after the notebook successfully trains and evaluates on Kaggle.
