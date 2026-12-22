# LGG MRI Brain Tumor Segmentation — Seven-Architecture Benchmark

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/PyTorch-Segmentation-red)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20LGG-20BEFF)](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
[![Task](https://img.shields.io/badge/Task-Binary%20Segmentation-purple)](#task-definition)

A reproducible research pipeline for training and comparing **seven deep-learning segmentation architectures** on the Kaggle LGG MRI Segmentation dataset. It uses 2-D FLAIR MRI slices and corresponding manual binary masks.

> **Scope and terminology:** this repository predicts the annotated FLAIR abnormality/tumor-region mask in the LGG dataset. It is a binary 2-D segmentation task. It is **not** Alzheimer's classification, BraTS WT/TC/ET multi-region segmentation, tumor grading, or a clinical diagnostic system.

## Contents

- [Dataset and Kaggle setup](#dataset-and-kaggle-setup)
- [Seven models](#seven-segmentation-models)
- [Quick start: run all seven](#quick-start-run-all-seven-models)
- [Train one model](#train-one-model)
- [Inference](#inference)
- [Data pipeline and leakage prevention](#data-pipeline-and-leakage-prevention)
- [Model details](#model-details)
- [Training configuration](#training-configuration)
- [Metrics and comparison](#metrics-and-comparison)
- [Output structure](#output-structure)
- [Reproducibility and fair comparison](#reproducibility-and-fair-comparison)
- [Troubleshooting](#troubleshooting)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [References](#references)

## Dataset and Kaggle setup

**Dataset:** [LGG MRI Segmentation — Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)

The dataset contains FLAIR MRI slices from lower-grade glioma patients and associated expert/manual segmentation masks. The loader discovers image-mask pairs from the downloaded directory rather than assuming a fixed number of slices.

Typical Kaggle input layout:

```text
/kaggle/input/lgg-mri-segmentation/
└── kaggle_3m/
    ├── data.csv
    ├── TCGA_.../
    │   ├── TCGA_..._1.tif
    │   ├── TCGA_..._1_mask.tif
    │   ├── TCGA_..._2.tif
    │   └── TCGA_..._2_mask.tif
    └── ...
```

The exact mount directory may differ depending on the Kaggle dataset slug/version. In a Kaggle Notebook:

1. Open [the Kaggle dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) and click **New Notebook**, or create a notebook separately.
2. In Notebook settings, enable a GPU accelerator.
3. Add the LGG MRI Segmentation dataset as notebook input.
4. Clone this repository and install requirements.
5. Run the dataset discovery cell below and use the path it prints.

```python
from pathlib import Path

for candidate in Path("/kaggle/input").glob("*"):
    possible_root = candidate / "kaggle_3m"
    if possible_root.is_dir():
        print("LGG data root:", possible_root)
```

Clone and install:

```python
!git clone https://github.com/Arafat-shuvo/cnn_alzheimers.git
%cd cnn_alzheimers
!pip install -q -r requirements.txt
```

If the dataset is mounted at the default path, set:

```python
DATA_DIR = "/kaggle/input/lgg-mri-segmentation/kaggle_3m"
```

Otherwise replace it with the directory discovered above.

### Kaggle references for every experiment

All seven experiments use the same Kaggle LGG dataset. These are dataset links, not seven separate pre-created Kaggle Notebooks; launch a notebook from the dataset page or run the commands below in your own notebook.

| Model experiment | Kaggle dataset | Training command |
|---|---|---|
| U-Net | [Open LGG MRI on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `--model unet` |
| U-Net++ | [Open LGG MRI on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `--model unetplusplus` |
| SCSE Attention U-Net | [Open LGG MRI on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `--model attention_unet` |
| DeepLabV3+ | [Open LGG MRI on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `--model deeplabv3plus` |
| FPN | [Open LGG MRI on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `--model fpn` |
| PSPNet | [Open LGG MRI on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `--model pspnet` |
| MAnet | [Open LGG MRI on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `--model manet` |

## Seven segmentation models

The implementation uses the [Segmentation Models PyTorch (SMP)](https://github.com/qubvel-org/segmentation_models.pytorch) model library. All architectures are configured for one-channel input and one binary output channel. The default encoder is ResNet-34 and encoder weights are randomly initialized (`encoder_weights=None`), so no external pretrained weights need to be downloaded during Kaggle runs.

| # | Architecture | Implementation | Main idea |
|---:|---|---|---|
| 1 | U-Net | `unet` | Encoder-decoder with symmetric skip connections |
| 2 | U-Net++ | `unetplusplus` | Nested/dense skip pathways to reduce semantic gap |
| 3 | SCSE Attention U-Net | `attention_unet` | U-Net with spatial and channel squeeze-excitation attention in decoder |
| 4 | DeepLabV3+ | `deeplabv3plus` | Atrous Spatial Pyramid Pooling (ASPP) and decoder refinement |
| 5 | Feature Pyramid Network | `fpn` | Multi-scale feature fusion through a pyramid decoder |
| 6 | PSPNet | `pspnet` | Pyramid pooling for multi-scale contextual information |
| 7 | MAnet | `manet` | Multi-scale attention decoder |

**Attention implementation note:** `attention_unet` is a U-Net with SMP's SCSE decoder attention. It should be described precisely as an SCSE-attention U-Net variant, not claimed to be an exact reproduction of every original Attention U-Net implementation.

### Model documentation

- [SMP U-Net](https://smp.readthedocs.io/en/latest/models.html#unet)
- [SMP U-Net++](https://smp.readthedocs.io/en/latest/models.html#unetplusplus)
- [SMP DeepLabV3+](https://smp.readthedocs.io/en/latest/models.html#deeplabv3plus)
- [SMP FPN](https://smp.readthedocs.io/en/latest/models.html#fpn)
- [SMP PSPNet](https://smp.readthedocs.io/en/latest/models.html#pspnet)
- [SMP MAnet](https://smp.readthedocs.io/en/latest/models.html#manet)

## Quick start: run all seven models

The experiment runner trains each architecture sequentially. It writes each model's checkpoint and metrics to its own subdirectory and creates a combined comparison CSV/JSON at the end.

```bash
python train_all.py \
  --data-dir /kaggle/input/lgg-mri-segmentation/kaggle_3m \
  --output-dir /kaggle/working/lgg_seven_model_benchmark \
  --image-size 256 \
  --batch-size 8 \
  --epochs 40 \
  --seed 42
```

Use a lower batch size (for example 4) if GPU memory is limited. For a quick pipeline smoke test, use `--epochs 2 --batch-size 2`; those short-run metrics are only for checking that the code executes, not for reporting model performance.

Run only selected models:

```bash
python train_all.py \
  --data-dir /path/to/kaggle_3m \
  --models unet unetplusplus attention_unet \
  --epochs 40
```

The runner continues to the next architecture if one subprocess fails, records the failed model in the summary, and does not silently treat a failed run as a successful experiment.

## Train one model

You can also train each architecture individually. Each command below uses the same dataset and evaluation pipeline.

```bash
# 1. U-Net
python train.py --data-dir /path/to/kaggle_3m --model unet --output-dir outputs/unet

# 2. U-Net++
python train.py --data-dir /path/to/kaggle_3m --model unetplusplus --output-dir outputs/unetplusplus

# 3. SCSE Attention U-Net
python train.py --data-dir /path/to/kaggle_3m --model attention_unet --output-dir outputs/attention_unet

# 4. DeepLabV3+
python train.py --data-dir /path/to/kaggle_3m --model deeplabv3plus --output-dir outputs/deeplabv3plus

# 5. FPN
python train.py --data-dir /path/to/kaggle_3m --model fpn --output-dir outputs/fpn

# 6. PSPNet
python train.py --data-dir /path/to/kaggle_3m --model pspnet --output-dir outputs/pspnet

# 7. MAnet
python train.py --data-dir /path/to/kaggle_3m --model manet --output-dir outputs/manet
```

Common optional arguments:

- `--encoder resnet34`: shared feature encoder.
- `--image-size 256`: square input resolution, divisible by 16.
- `--batch-size 8`: reduce for smaller GPUs.
- `--epochs 40`: maximum epochs.
- `--lr 0.001`: initial AdamW learning rate.
- `--seed 42`: reproducible patient split and random seed.
- `--patience 8`: early stopping patience.
- `--num-workers 2`: data-loader worker count.

## Inference

Each checkpoint stores its architecture name and encoder. The prediction script reads these fields, reconstructs the correct model, and writes a binary TIFF mask plus a visualization.

```bash
python predict.py \
  --checkpoint /kaggle/working/lgg_seven_model_benchmark/unet/best_model.pth \
  --image /path/to/patient/slice.tif \
  --output /kaggle/working/unet_prediction.png
```

Change the checkpoint path to `unetplusplus`, `attention_unet`, `deeplabv3plus`, `fpn`, `pspnet`, or `manet` to use the other trained models.

## Data pipeline and leakage prevention

### Image-mask discovery

- Recursively scans nested patient folders for `.tif` and `.tiff` images.
- Ignores files whose names end in `_mask`.
- Requires a matching sibling mask named `<image_stem>_mask.tif` (or matching alternate TIFF suffix).
- Uses the parent patient directory as the patient/group identifier.
- Does not upload or commit the Kaggle dataset to GitHub.

### Patient-level splitting

The split is performed by patient ID, not by randomly splitting individual MRI slices. The default target proportions are 70% training, 15% validation, and 15% test. The split code asserts that the patient ID sets are disjoint.

This is important because adjacent slices from the same patient are correlated. A slice-level random split can leak patient-specific information into both training and test sets and overstate generalization.

All seven models use the same seed and split algorithm. Record the actual patient and slice counts printed by each run.

### Preprocessing

1. Read TIFF image and corresponding mask.
2. Convert multi-channel images to grayscale when needed.
3. Normalize MRI intensity using the 1st and 99th percentiles per slice, then clip to [0, 1].
4. Resize MRI using bilinear interpolation.
5. Resize masks using nearest-neighbor interpolation to preserve discrete labels.
6. Convert all nonzero mask pixels to foreground class 1.
7. Apply random horizontal flip to training samples only.

No validation/test augmentation is applied.

## Model details

### 1. U-Net

A contracting encoder captures contextual features, while the expanding decoder recovers spatial detail. Skip connections concatenate encoder features with decoder features at matching resolutions. It is a strong baseline for biomedical image segmentation.

### 2. U-Net++

U-Net++ introduces nested skip pathways and intermediate decoder nodes. These pathways progressively bridge the semantic gap between encoder and decoder feature maps. It can be more computationally expensive than standard U-Net.

### 3. SCSE Attention U-Net

This experiment uses the U-Net architecture with concurrent spatial and channel squeeze-and-excitation attention in decoder blocks. The attention mechanism recalibrates feature responses and may help emphasize relevant structures. It is an attention-enhanced U-Net variant.

### 4. DeepLabV3+

DeepLabV3+ combines atrous convolution and Atrous Spatial Pyramid Pooling to capture contextual information at multiple receptive-field scales, followed by a decoder that refines boundaries. It was originally developed for semantic segmentation.

### 5. FPN

Feature Pyramid Network combines semantically strong high-level features with spatially finer lower-level features through top-down and lateral connections. It produces multi-scale segmentation features.

### 6. PSPNet

Pyramid Scene Parsing Network aggregates contextual information at multiple spatial pooling scales. This global and regional context can complement local MRI features.

### 7. MAnet

MAnet uses a multi-scale attention decoder to combine information across feature levels. It provides a distinct decoder design for comparison with U-Net-style models.

## Training configuration

| Component | Default |
|---|---|
| Task | Binary 2-D segmentation |
| Input modality | FLAIR MRI |
| Input channels | 1 |
| Output channels | 1 |
| Encoder | ResNet-34 |
| Encoder initialization | Random (no downloaded pretrained weights) |
| Input resolution | 256 × 256 |
| Loss | BCE with logits + soft Dice loss |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| LR scheduler | ReduceLROnPlateau |
| Batch size | 8 in all-model runner; 16 for single-model trainer |
| Maximum epochs | 40 |
| Early stopping | 8 epochs without validation Dice improvement |
| Threshold | 0.5 |
| Seed | 42 |
| Mixed precision | Enabled automatically on CUDA |

For a fair comparison, keep the split, encoder, image size, loss, optimizer, learning rate, batch size, epoch budget, augmentation, threshold and random seed consistent across architectures. Note that different architectures can have different memory requirements; if you change batch size for one model, document it and consider gradient accumulation or a consistent smaller batch size for all.

## Metrics and comparison

The trainer computes global pixel-level metrics at threshold 0.5:

- **Dice coefficient:** overlap between prediction and reference mask.
- **Intersection over Union (IoU):** intersection divided by union.
- **Precision:** fraction of predicted foreground pixels that are true foreground.
- **Recall/Sensitivity:** fraction of reference foreground pixels recovered by the prediction.

The combined runner writes `comparison_summary.csv` and `comparison_summary.json`. Each model also has its own `test_metrics.json`.

Do not compare models using validation scores alone and do not select hyperparameters using test metrics. The test split is reserved for final evaluation. For a stronger paper, add repeated patient-level cross-validation, confidence intervals across patients, patient-level aggregation, threshold analysis, and statistical comparison.

## Output structure

```text
/kaggle/working/lgg_seven_model_benchmark/
├── unet/
│   ├── best_model.pth
│   ├── history.csv
│   ├── test_metrics.json
│   ├── training_curves.png
│   └── test_predictions.png
├── unetplusplus/
├── attention_unet/
├── deeplabv3plus/
├── fpn/
├── pspnet/
├── manet/
├── comparison_summary.csv
└── comparison_summary.json
```

The exact output files are created after successful training/evaluation. No benchmark values are pre-filled or fabricated in this repository.

## Reproducibility and fair comparison

- Keep a fixed patient-level split seed for all architectures.
- Save the exact Kaggle dataset version and source URL in experiment notes.
- Record Kaggle GPU type, CUDA/PyTorch versions, Python version, batch size, image size and training time.
- Report parameter count and inference time in a future benchmark extension.
- Run more than one seed or patient-level cross-validation before making strong claims.
- Preserve the test set until all model and hyperparameter decisions are complete.
- Keep the model checkpoint, training history and test report together.
- Verify the actual dataset pair count and patient counts from the notebook logs.

## Troubleshooting

**Dataset path not found:** Kaggle input mount names can differ. List `/kaggle/input` and pass the folder containing the patient subdirectories to `--data-dir`.

**CUDA out of memory:** reduce `--batch-size` to 4 or 2. If necessary, reduce image size to 224 or 192 (keep divisible by 16) and record the change.

**No image-mask pairs found:** confirm that the dataset is attached and the TIFF masks use the expected `_mask` suffix. Check whether the root points to `kaggle_3m`, not one level above or below.

**Package installation issue:** rerun `pip install -q -r requirements.txt` in the active Kaggle notebook session. SMP installs its own compatible model dependencies.

**One architecture fails:** `train_all.py` records the failure and proceeds to the next model. Inspect the full traceback and environment before interpreting the comparison table; a failed run is not a model score.

**Kaggle session time limit:** train models separately in multiple sessions, preserving each output directory/checkpoint. Use identical split seed and configuration. The runner is sequential and does not guarantee all seven finish within every Kaggle session quota.

## Limitations and responsible use

- This dataset is a lower-grade glioma FLAIR slice dataset with binary masks. It does not provide the full multi-modal BraTS target labels.
- This is 2-D slice-wise segmentation, not 3-D volumetric segmentation.
- Pixel-level metrics can be dominated by background pixels or by large lesions; report patient-level results and class balance as well.
- A single hold-out split is not enough to establish robust clinical generalization.
- Results may not transfer to other institutions, scanners, modalities, tumor grades, or patient populations.
- Dataset license and terms must be checked on the Kaggle page. The dataset is not redistributed here.
- This repository is for research and education only. It is not clinically validated and must not be used for diagnosis, triage, or treatment decisions.

## References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*. [arXiv](https://arxiv.org/abs/1505.04597)
2. Zhou, Z., Siddiquee, M. M. R., Tajbakhsh, N., & Liang, J. (2018). UNet++: A Nested U-Net Architecture for Medical Image Segmentation. [arXiv](https://arxiv.org/abs/1807.10165)
3. Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabV3+). [arXiv](https://arxiv.org/abs/1802.02611)
4. Lin, T.-Y. et al. (2017). Feature Pyramid Networks for Object Detection. [arXiv](https://arxiv.org/abs/1612.03144)
5. Zhao, H. et al. (2017). Pyramid Scene Parsing Network. [arXiv](https://arxiv.org/abs/1612.01105)
6. Squeeze-and-Excitation Networks. Hu, J., Shen, L., & Sun, G. (2018). [arXiv](https://arxiv.org/abs/1709.01507)
7. [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch) — implementation library and model API.
8. [Kaggle LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) — dataset source and license details.

## Repository files

- `models.py`: seven-architecture model factory.
- `train.py`: single-model training and test evaluation.
- `train_all.py`: sequential seven-model benchmark runner.
- `predict.py`: inference using the architecture stored in a checkpoint.
- `KAGGLE_NOTEBOOK.md`: Kaggle setup and execution walkthrough.
- `requirements.txt`: Python dependencies.

---

**Research note:** This codebase provides the experiment pipeline. Actual Dice/IoU results only exist after the models have been trained and evaluated on Kaggle; do not report unexecuted or smoke-test numbers as final results.
