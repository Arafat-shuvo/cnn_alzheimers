# LGG MRI Brain Tumor Segmentation
## Seven Deep-Learning Architectures for 2D FLAIR MRI Segmentation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20LGG-20BEFF)](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
[![Task](https://img.shields.io/badge/Task-Binary%20Segmentation-purple)](#task-definition)
[![Framework](https://img.shields.io/badge/Library-Segmentation%20Models%20PyTorch-orange)](https://github.com/qubvel-org/segmentation_models.pytorch)

A reproducible deep-learning project for **binary brain-tumor-region segmentation from FLAIR MRI slices**. The repository provides a common data pipeline and training interface for seven segmentation architectures: U-Net, U-Net++, SCSE Attention U-Net, DeepLabV3+, FPN, PSPNet, and MAnet.

The project is designed for educational and research experimentation using the publicly available Kaggle LGG MRI Segmentation dataset.

> **Task scope:** this repository works with 2D FLAIR MRI images and their corresponding binary segmentation masks. It is not Alzheimer's disease classification, tumor grading, BraTS whole-tumor/core/enhancing-tumor multi-class segmentation, or a clinically validated diagnostic system.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Dataset Structure](#dataset-structure)
- [Seven Segmentation Architectures](#seven-segmentation-architectures)
- [Architecture Details](#architecture-details)
- [Environment and Installation](#environment-and-installation)
- [Kaggle Notebook Setup](#kaggle-notebook-setup)
- [Training](#training)
- [Data Preparation and Preprocessing](#data-preparation-and-preprocessing)
- [Patient-Level Data Splitting](#patient-level-data-splitting)
- [Model Configuration](#model-configuration)
- [Loss Function](#loss-function)
- [Evaluation Metrics](#evaluation-metrics)
- [Inference](#inference)
- [Project Structure](#project-structure)
- [Reproducibility Guidelines](#reproducibility-guidelines)
- [Computational Considerations](#computational-considerations)
- [Limitations](#limitations)
- [Ethical and Responsible Use](#ethical-and-responsible-use)
- [References](#references)

---

## Project Overview

Medical image segmentation is an important computer-vision task in which a model identifies and delineates regions of interest within medical images. In brain MRI analysis, segmentation can support the quantitative study of abnormal tissue regions and provide a basis for further image-analysis research.

This project establishes a shared experimental pipeline to train and evaluate seven encoder-decoder or multi-scale segmentation architectures on the same dataset. The intention is to make the model implementations, data handling, training configuration, and evaluation procedure transparent and reproducible.

### Task Definition

- **Input:** a 2D FLAIR MRI slice.
- **Target:** its corresponding binary segmentation mask.
- **Foreground class:** annotated abnormal/tumor region.
- **Background class:** all remaining pixels.
- **Learning task:** supervised binary semantic segmentation.
- **Output:** a predicted foreground probability map and thresholded binary mask.

The repository does not infer tumor grade, molecular subtype, prognosis, or Alzheimer's disease status.

### Research Objectives

1. Implement seven established segmentation architectures through a consistent model interface.
2. Apply a common image-mask loading and preprocessing pipeline.
3. Split data by patient/group rather than by individual slice to reduce patient-level data leakage.
4. Use a consistent training and evaluation protocol across model families.
5. Provide reproducible command-line training and inference workflows.
6. Preserve model configuration and training artifacts for later analysis.

---

## Dataset

### Kaggle LGG MRI Segmentation Dataset

**Dataset name:** LGG MRI Segmentation  
**Kaggle author:** Mateusz Buda  
**Dataset page:** https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation

This dataset contains FLAIR MRI images from patients with lower-grade glioma (LGG), together with corresponding manually prepared segmentation masks. The masks identify the annotated tumor/abnormality region in each image.

| Dataset property | Description |
|---|---|
| Dataset name | LGG MRI Segmentation |
| Source | Kaggle |
| Modality | FLAIR MRI |
| Image type | 2D MRI slices |
| Image format | TIFF (.tif) |
| Annotation | Corresponding binary segmentation masks |
| Learning task | Binary semantic segmentation |
| Input channels | 1 (grayscale) |
| Output channels | 1 (foreground probability/logit map) |
| Dataset page | [Mateusz Buda — LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |

**Important dataset note:** the exact number of usable image-mask pairs and patient groups should be read from the downloaded dataset version at runtime. This project discovers pairs from the directory structure instead of hard-coding a dataset count.

### Download and access the dataset

1. Open the [LGG MRI Segmentation dataset on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation).
2. Sign in to Kaggle.
3. Open the dataset page and use **New Notebook**, or attach the dataset to an existing Kaggle Notebook.
4. In the notebook settings, enable a GPU accelerator if available.
5. Confirm the dataset is visible under `/kaggle/input/`.
6. Use the discovered directory as the `--data-dir` argument.

The dataset is not included in this GitHub repository. Users must obtain it from Kaggle and comply with the dataset's terms and license.

### Kaggle dataset link used by all seven models

Every architecture in this repository uses the **same dataset**; there are not seven different datasets.

| Experiment | Dataset |
|---|---|
| U-Net | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |
| U-Net++ | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |
| SCSE Attention U-Net | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |
| DeepLabV3+ | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |
| FPN | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |
| PSPNet | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |
| MAnet | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |

---

## Dataset Structure

The Kaggle dataset is expected to contain patient-specific directories with image files and matching mask files. A typical layout resembles:

```text
/kaggle/input/lgg-mri-segmentation/
└── kaggle_3m/
    ├── data.csv
    ├── TCGA_.../
    │   ├── TCGA_..._1.tif
    │   ├── TCGA_..._1_mask.tif
    │   ├── TCGA_..._2.tif
    │   ├── TCGA_..._2_mask.tif
    │   └── ...
    └── ...
```

The actual folder and file names depend on the dataset version and Kaggle mount name. The data loader recursively searches for TIFF images and their matching mask files.

### Image and mask relationship

- An MRI image is the model input.
- The corresponding `_mask` TIFF file is the ground-truth annotation.
- The image and mask must refer to the same patient and slice.
- The mask is converted to a binary foreground/background representation for this task.

---

## Seven Segmentation Architectures

All seven models are available through the project's model factory in `models.py`.

| No. | Model | Model identifier | Main architectural concept |
|---:|---|---|---|
| 1 | U-Net | `unet` | Encoder-decoder with skip connections |
| 2 | U-Net++ | `unetplusplus` | Nested dense skip pathways |
| 3 | SCSE Attention U-Net | `attention_unet` | U-Net decoder with spatial and channel attention |
| 4 | DeepLabV3+ | `deeplabv3plus` | Atrous Spatial Pyramid Pooling and decoder |
| 5 | Feature Pyramid Network | `fpn` | Multi-scale feature pyramid |
| 6 | PSPNet | `pspnet` | Pyramid pooling and contextual aggregation |
| 7 | MAnet | `manet` | Multi-scale attention decoder |

### Shared model interface

The architectures are configured for:

- One input channel for grayscale FLAIR MRI.
- One output channel for binary segmentation.
- ResNet-34 as the default encoder.
- Random encoder initialization by default (`encoder_weights=None`).

Using a shared encoder configuration helps keep the architecture comparison easier to interpret. No pretrained encoder weights are downloaded by the default configuration.

### Implementation library

The project uses [Segmentation Models PyTorch (SMP)](https://github.com/qubvel-org/segmentation_models.pytorch), a PyTorch library that provides commonly used semantic-segmentation architectures.

**Attention implementation clarification:** the `attention_unet` identifier uses U-Net with SMP's SCSE (spatial and channel squeeze-and-excitation) decoder attention. It is an attention-enhanced U-Net variant; it should not be described as an exact reproduction of every implementation of the original Attention U-Net paper.

---

## Architecture Details

### 1. U-Net

U-Net is a convolutional encoder-decoder architecture designed for biomedical image segmentation.

**Main components:**
- Contracting path for feature extraction.
- Expanding path for spatial reconstruction.
- Skip connections between encoder and decoder stages.
- Convolution, normalization, and activation blocks.

The skip connections transfer spatial information from encoder layers to decoder layers. This helps the network recover localization details while using deeper features for context.

**Role in this project:** baseline segmentation architecture.

Reference: [U-Net — Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597)

### 2. U-Net++

U-Net++ extends the conventional U-Net with nested and redesigned skip pathways.

**Main components:**
- Encoder feature hierarchy.
- Nested decoder nodes.
- Dense feature connections between intermediate stages.
- Multi-level feature aggregation.

The nested pathways are intended to reduce the semantic gap between encoder and decoder feature maps.

**Role in this project:** evaluate a nested skip-connection architecture.

Reference: [UNet++ — Zhou et al.](https://arxiv.org/abs/1807.10165)

### 3. SCSE Attention U-Net

This project implements an attention-enhanced U-Net using spatial and channel squeeze-and-excitation (SCSE) attention in the decoder.

**Main components:**
- U-Net encoder-decoder structure.
- Channel-wise feature recalibration.
- Spatial feature recalibration.
- Attention-enhanced decoder features.

Channel attention recalibrates feature channels, while spatial attention emphasizes informative spatial locations.

**Role in this project:** investigate attention-based feature recalibration for MRI segmentation.

Reference: [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)

### 4. DeepLabV3+

DeepLabV3+ combines multi-scale contextual feature extraction with a decoder for segmentation refinement.

**Main components:**
- Atrous convolution.
- Atrous Spatial Pyramid Pooling (ASPP).
- Multi-scale contextual feature extraction.
- Decoder-based spatial refinement.

Atrous convolution expands the receptive field without requiring the same increase in the number of parameters as standard large-kernel convolution.

**Role in this project:** evaluate an ASPP-based segmentation architecture.

Reference: [Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1802.02611)

### 5. Feature Pyramid Network (FPN)

FPN combines feature maps from different encoder stages through a top-down pathway and lateral connections.

**Main components:**
- Multi-level encoder features.
- Top-down feature propagation.
- Lateral feature connections.
- Pyramid-based feature fusion.

The architecture combines high-level semantic information with lower-level spatial detail.

**Role in this project:** evaluate multi-scale feature fusion.

Reference: [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144)

### 6. PSPNet

Pyramid Scene Parsing Network aggregates contextual information at multiple spatial scales.

**Main components:**
- Feature extraction backbone.
- Pyramid pooling module.
- Multi-scale contextual aggregation.
- Segmentation prediction head.

The pyramid pooling module captures global and regional context that may complement local image features.

**Role in this project:** evaluate contextual pyramid pooling for segmentation.

Reference: [Pyramid Scene Parsing Network](https://arxiv.org/abs/1612.01105)

### 7. MAnet

MAnet is a segmentation architecture with a multi-scale attention decoder.

**Main components:**
- Encoder feature extraction.
- Multi-scale feature processing.
- Attention-based decoder operations.
- Segmentation output head.

**Role in this project:** evaluate a multi-scale attention-based decoder alongside conventional and pyramid-based architectures.

Implementation reference: [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch)

---

## Environment and Installation

### Requirements

- Python 3.10 or newer (use a Python version supported by the installed PyTorch release).
- PyTorch.
- torchvision.
- segmentation-models-pytorch.
- NumPy.
- pandas.
- Pillow.
- OpenCV.
- scikit-learn.
- Matplotlib.
- tqdm.

### Clone the repository

```bash
git clone https://github.com/Arafat-shuvo/cnn_alzheimers.git
cd cnn_alzheimers
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Verify PyTorch and GPU availability

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

A CUDA-enabled environment is recommended for training. CPU execution may be substantially slower.

---

## Kaggle Notebook Setup

### 1. Discover the mounted dataset directory

Kaggle mount paths can vary. Use this cell to locate the dataset:

```python
from pathlib import Path

for candidate in Path("/kaggle/input").glob("*"):
    possible_root = candidate / "kaggle_3m"
    if possible_root.is_dir():
        print("Dataset directory:", possible_root)
```

If the dataset is mounted under another directory structure, inspect the contents of `/kaggle/input` and pass the directory containing the patient folders to the training command.

### 2. Clone the project

```python
!git clone https://github.com/Arafat-shuvo/cnn_alzheimers.git
%cd cnn_alzheimers
!pip install -q -r requirements.txt
```

### 3. Check GPU

```python
import torch

assert torch.cuda.is_available(), "Enable a GPU accelerator in Kaggle settings."
print(torch.cuda.get_device_name(0))
```

### 4. Set the dataset path

For the common Kaggle mount layout:

```python
DATA_DIR = "/kaggle/input/lgg-mri-segmentation/kaggle_3m"
```

If the discovered directory differs, update `DATA_DIR` accordingly.

---

## Training

### Train all seven models sequentially

The repository includes `train_all.py`, which launches the individual training process for each selected architecture.

```bash
python train_all.py \
  --data-dir /kaggle/input/lgg-mri-segmentation/kaggle_3m \
  --output-dir /kaggle/working/lgg_seven_model_benchmark \
  --image-size 256 \
  --batch-size 8 \
  --epochs 40 \
  --seed 42
```

The runner processes the models sequentially. This avoids attempting to keep all seven networks in GPU memory at the same time.

### Select a subset of models

```bash
python train_all.py \
  --data-dir /path/to/kaggle_3m \
  --models unet unetplusplus attention_unet \
  --epochs 40
```

### Train one architecture

Each model can also be trained independently.

**U-Net**
```bash
python train.py --data-dir /path/to/kaggle_3m --model unet --output-dir outputs/unet
```

**U-Net++**
```bash
python train.py --data-dir /path/to/kaggle_3m --model unetplusplus --output-dir outputs/unetplusplus
```

**SCSE Attention U-Net**
```bash
python train.py --data-dir /path/to/kaggle_3m --model attention_unet --output-dir outputs/attention_unet
```

**DeepLabV3+**
```bash
python train.py --data-dir /path/to/kaggle_3m --model deeplabv3plus --output-dir outputs/deeplabv3plus
```

**FPN**
```bash
python train.py --data-dir /path/to/kaggle_3m --model fpn --output-dir outputs/fpn
```

**PSPNet**
```bash
python train.py --data-dir /path/to/kaggle_3m --model pspnet --output-dir outputs/pspnet
```

**MAnet**
```bash
python train.py --data-dir /path/to/kaggle_3m --model manet --output-dir outputs/manet
```

### Common training arguments

| Argument | Purpose |
|---|---|
| `--data-dir` | Directory containing patient folders and MRI-mask pairs |
| `--model` | Architecture identifier |
| `--encoder` | Encoder backbone (default: ResNet-34) |
| `--output-dir` | Directory for model artifacts |
| `--image-size` | Input image resolution |
| `--batch-size` | Number of samples per batch |
| `--epochs` | Maximum number of training epochs |
| `--lr` | Initial learning rate |
| `--seed` | Random seed |
| `--patience` | Early-stopping patience |
| `--num-workers` | DataLoader worker count |

For a short pipeline check, a small epoch count can be used to verify that data loading, forward propagation, loss computation, and checkpoint writing work. Such a smoke test is not a substitute for a properly configured experiment.

---

## Data Preparation and Preprocessing

The data pipeline pairs each MRI slice with its corresponding segmentation mask.

### Image-mask pairing

1. Recursively scan the dataset directory for TIFF files.
2. Exclude files whose names identify them as masks.
3. Locate the corresponding mask using the image filename stem and the `_mask` suffix.
4. Validate that the image and mask can be read.
5. Associate the pair with its patient/group directory.

An image without a valid matching mask should not be treated as a supervised training example.

### Preprocessing workflow

The intended preprocessing sequence is:

1. Read the MRI slice and corresponding mask.
2. Convert the MRI to grayscale if necessary.
3. Normalize image intensity using per-image percentile scaling.
4. Clip normalized intensity values to the range [0, 1].
5. Resize the MRI image using bilinear interpolation.
6. Resize the segmentation mask using nearest-neighbor interpolation.
7. Convert nonzero mask pixels to foreground class 1.
8. Convert arrays to tensors with the required channel dimensions.

**Why different interpolation methods?** Bilinear interpolation is appropriate for continuous image intensities. Nearest-neighbor interpolation is used for masks to avoid creating intermediate label values along class boundaries.

### Data augmentation

Training-only augmentation may include random horizontal flipping. Validation and test images should not receive random augmentation.

Any additional augmentation—rotation, scaling, elastic deformation, brightness or contrast adjustment—should be documented and applied consistently according to the experimental protocol.

---

## Patient-Level Data Splitting

MRI slices from the same patient are correlated. Randomly assigning individual slices to training and test sets can cause patient-level leakage and produce an overly optimistic estimate of generalization.

For this reason, the project groups samples by patient identifier and performs the split at patient level.

### Intended split proportions

| Subset | Target proportion | Purpose |
|---|---:|---|
| Training | 70% | Model parameter optimization |
| Validation | 15% | Model selection and early stopping |
| Test | 15% | Final held-out evaluation |

These are target proportions; the exact number of patients and slices in each subset depends on the available dataset and group assignment.

### Split requirements

- A patient must belong to only one subset.
- The same split seed should be used for all seven models.
- Validation data should be used for model selection, not final reporting.
- Test data should remain held out until the model configuration is finalized.
- Record patient counts and slice counts for each subset.

---

## Model Configuration

The default shared configuration is summarized below. Always check the command-line options and training script in the current branch if you change defaults.

| Configuration | Default setting |
|---|---|
| Learning task | Binary 2D segmentation |
| Input modality | FLAIR MRI |
| Input channels | 1 |
| Output channels | 1 |
| Encoder backbone | ResNet-34 |
| Encoder weights | None (random initialization) |
| Input resolution | 256 × 256 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss | Binary cross-entropy with logits + soft Dice |
| LR scheduler | ReduceLROnPlateau |
| Batch size | 8 in the all-model runner |
| Maximum epochs | 40 |
| Early stopping | Validation-based patience |
| Binary threshold | 0.5 |
| Random seed | 42 |
| Mixed precision | Used when supported by CUDA |

For a fair architecture comparison, keep the patient split, preprocessing, image resolution, optimizer, learning-rate policy, loss, batch size, epoch budget, augmentation, and evaluation threshold consistent. If a model requires a different batch size due to memory constraints, document the change.

---

## Loss Function

The task is binary segmentation. The model produces a foreground logit for each pixel. The logits are converted to probabilities using the sigmoid function.

### Binary Cross-Entropy with Logits

For a target pixel label y and predicted logit z:

`BCE(y,z) = -[y log(σ(z)) + (1-y) log(1-σ(z))]`

where `σ(z)` is the sigmoid probability.

Binary cross-entropy penalizes pixel-wise classification errors.

### Soft Dice Loss

The Dice coefficient measures overlap between the predicted foreground probability map and the ground-truth mask.

`Dice = (2 × Σ(p_i y_i) + ε) / (Σp_i + Σy_i + ε)`

`DiceLoss = 1 - Dice`

where:
- `p_i` is the predicted foreground probability for pixel i.
- `y_i` is the ground-truth binary label.
- `ε` is a small smoothing constant.

### Combined objective

`TotalLoss = BCEWithLogitsLoss + SoftDiceLoss`

The combined objective incorporates pixel-wise classification and region-overlap information.

---

## Evaluation Metrics

The evaluation pipeline uses thresholded binary predictions and compares them with the corresponding ground-truth masks.

Let:
- TP = true-positive foreground pixels.
- FP = false-positive foreground pixels.
- FN = false-negative foreground pixels.
- TN = true-negative background pixels.

### Dice Similarity Coefficient

`Dice = 2TP / (2TP + FP + FN)`

Dice measures the overlap between predicted and reference foreground regions.

### Intersection over Union (IoU)

`IoU = TP / (TP + FP + FN)`

IoU measures the intersection relative to the union of the predicted and reference regions.

### Precision

`Precision = TP / (TP + FP)`

Precision indicates how many predicted foreground pixels are true foreground pixels.

### Recall / Sensitivity

`Recall = TP / (TP + FN)`

Recall indicates how much of the reference foreground region is recovered.

### Specificity

`Specificity = TN / (TN + FP)`

Specificity measures the correct identification of background pixels.

### F1-score

For binary foreground segmentation, the F1-score is equivalent to the Dice coefficient when calculated from the same confusion counts:

`F1 = 2 × Precision × Recall / (Precision + Recall)`

Metric aggregation must be stated clearly. Global pixel aggregation and per-patient averaging are not equivalent, particularly when patient lesion sizes differ. For research reporting, patient-level metrics and the aggregation method should be documented.

---

## Inference

The prediction script reconstructs the model architecture using metadata stored in the checkpoint.

Example:

```bash
python predict.py \
  --checkpoint /path/to/best_model.pth \
  --image /path/to/patient_slice.tif \
  --output /path/to/prediction.png
```

Use the checkpoint created for the desired architecture. The inference script should use the same preprocessing and image-size configuration as the corresponding training run.

The predicted probability map is thresholded to produce a binary mask. The threshold can affect the balance between false-positive and false-negative pixels; keep it fixed for a controlled comparison or document any threshold-selection procedure.

---

## Project Structure

```text
cnn_alzheimers/
│
├── models.py
│   └── Model factory for seven segmentation architectures
│
├── train.py
│   └── Single-architecture training and evaluation pipeline
│
├── train_all.py
│   └── Sequential runner for the seven model experiments
│
├── predict.py
│   └── Checkpoint-based image inference
│
├── KAGGLE_NOTEBOOK.md
│   └── Kaggle environment and execution guide
│
├── requirements.txt
│   └── Python dependencies
│
├── README.md
│   └── Project documentation
│
└── outputs/
    └── Training artifacts (created when experiments are run)
```

### Main source files

| File | Responsibility |
|---|---|
| `models.py` | Defines the seven supported architectures and model factory |
| `train.py` | Loads data, trains one selected model, and evaluates it |
| `train_all.py` | Runs multiple model training jobs sequentially |
| `predict.py` | Loads a checkpoint and predicts a segmentation mask |
| `KAGGLE_NOTEBOOK.md` | Explains Kaggle setup and notebook execution |
| `requirements.txt` | Lists project dependencies |

---

## Reproducibility Guidelines

For a reproducible experiment, record the following information:

- Kaggle dataset URL and dataset version/date accessed.
- Actual number of patients and image-mask pairs discovered.
- Patient IDs or a reproducible patient-level split manifest.
- Training, validation, and test patient counts.
- Python, PyTorch, CUDA, and SMP versions.
- GPU model and available memory.
- Architecture name and encoder configuration.
- Input image size and batch size.
- Loss function, optimizer, learning rate, and scheduler.
- Epoch budget and early-stopping configuration.
- Random seed and augmentation settings.
- Checkpoint-selection rule.
- Metric definitions and aggregation method.

Use the same patient-level split for every architecture. Keep the test set isolated from hyperparameter tuning and model selection.

---

## Computational Considerations

- Train models sequentially when GPU memory is limited.
- Reduce batch size if CUDA runs out of memory.
- Use mixed precision only when supported by the installed hardware and PyTorch version.
- Save checkpoints and logs to persistent Kaggle output storage.
- Kaggle sessions have runtime limits; seven full training jobs may need to be run across multiple sessions.
- If training is divided across sessions, preserve the same dataset version, split, seed, and configuration.
- A successful import or short smoke test does not establish that a full training experiment has completed.

---

## Limitations

1. **Binary annotation:** the project uses the supplied binary masks and does not separately segment BraTS-style whole tumor, tumor core, and enhancing tumor regions.
2. **2D processing:** the pipeline operates on individual 2D slices rather than full 3D MRI volumes.
3. **Single modality:** the specified input is FLAIR MRI; this project does not combine T1, T1ce, T2, or other modalities.
4. **Dataset scope:** the dataset represents a particular lower-grade glioma collection and may not represent all brain tumors, scanners, institutions, or patient populations.
5. **Annotation dependency:** model predictions are trained against the provided masks and inherit their annotation conventions and limitations.
6. **Generalization:** performance on one dataset does not establish clinical generalization.
7. **Compute constraints:** architecture size and decoder design can lead to different memory and runtime requirements.
8. **Reproducibility:** exact behavior may vary with package versions, hardware, and nondeterministic GPU operations.

---

## Ethical and Responsible Use

This repository is intended for academic, educational, and research purposes. It is not a medical device and has not been clinically validated.

- Do not use model outputs as a substitute for review by qualified medical professionals.
- Do not make diagnosis, treatment, or triage decisions based solely on predictions from this repository.
- Respect the dataset's license, terms of use, and attribution requirements.
- Do not publish patient-identifiable information.
- Clearly disclose dataset limitations and experimental protocol in any publication or presentation.

---

## References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). **U-Net: Convolutional Networks for Biomedical Image Segmentation.** MICCAI. [Paper](https://arxiv.org/abs/1505.04597)
2. Zhou, Z., Siddiquee, M. M. R., Tajbakhsh, N., & Liang, J. (2018). **UNet++: A Nested U-Net Architecture for Medical Image Segmentation.** [Paper](https://arxiv.org/abs/1807.10165)
3. Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). **Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation.** [Paper](https://arxiv.org/abs/1802.02611)
4. Lin, T.-Y. et al. (2017). **Feature Pyramid Networks for Object Detection.** [Paper](https://arxiv.org/abs/1612.03144)
5. Zhao, H. et al. (2017). **Pyramid Scene Parsing Network.** [Paper](https://arxiv.org/abs/1612.01105)
6. Hu, J., Shen, L., & Sun, G. (2018). **Squeeze-and-Excitation Networks.** [Paper](https://arxiv.org/abs/1709.01507)
7. **Segmentation Models PyTorch.** [GitHub repository](https://github.com/qubvel-org/segmentation_models.pytorch)
8. **LGG MRI Segmentation Dataset.** Mateusz Buda, Kaggle. [Dataset page](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)

---

## Acknowledgements

- The dataset authors and contributors who made the LGG MRI segmentation data available.
- The PyTorch community.
- The maintainers and contributors of Segmentation Models PyTorch.
- The authors of the segmentation architectures referenced in this documentation.

---

**Repository:** https://github.com/Arafat-shuvo/cnn_alzheimers

**Dataset:** https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation
