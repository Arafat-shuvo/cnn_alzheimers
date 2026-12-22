# Medical Imaging and Deep Learning Experiments

This repository contains deep-learning experiments for medical imaging and computer vision.

## LGG MRI Brain-Tumor Segmentation

A PyTorch U-Net pipeline for binary segmentation of FLAIR abnormalities in the Kaggle LGG MRI dataset.

- **Training:** `python train.py --data-dir /path/to/kaggle_3m --output-dir outputs/lgg_run`
- **Kaggle setup:** see [KAGGLE_NOTEBOOK.md](KAGGLE_NOTEBOOK.md)
- **Full methodology, data layout, metrics, limitations and inference:** see below and the [project README](README.md).

### Quick Kaggle run

```python
!git clone https://github.com/Arafat-shuvo/cnn_alzheimers.git
%cd cnn_alzheimers
!pip install -q -r requirements.txt
!python train.py --data-dir /kaggle/input/lgg-mri-segmentation/kaggle_3m --output-dir /kaggle/working/lgg_unet_run --image-size 256 --batch-size 16 --epochs 40
```

Dataset: [Kaggle LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). This is **binary FLAIR abnormality segmentation**, not BraTS multi-class segmentation and not Alzheimer's classification. The pipeline uses patient-wise train/validation/test splits to prevent slice-level leakage. See [KAGGLE_NOTEBOOK.md](KAGGLE_NOTEBOOK.md) for complete instructions and [train.py](train.py) for implementation.

**Medical disclaimer:** research/educational software only; not clinically validated and not intended for diagnosis or treatment decisions.
