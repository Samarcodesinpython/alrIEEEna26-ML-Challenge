<p align="center">
  <h1 align="center">🏆 alrIEEEna'26 — ML Challenge</h1>
  <p align="center">
    <strong>Team Coders Creed (G506/1)</strong> · IEEE Student Branch, GEHU Dehradun
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Model-EfficientNet--B2-blueviolet?style=for-the-badge" alt="Model">
    <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Classes-397-green?style=for-the-badge" alt="Classes">
    <img src="https://img.shields.io/badge/Platform-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle">
  </p>
</p>

---

## 📋 Overview

This repository contains our solution for the **alrIEEEna'26 Machine Learning Challenge** — a state-level image classification competition organized by the IEEE Student Branch at Graphic Era Hill University, Dehradun.

**Objective:** Classify **62,145 images** across **397 distinct classes** using deep learning, optimizing for F1 Score (Macro/Weighted) and Accuracy.

---

## 🧠 Approach

### Model Architecture

We fine-tuned **EfficientNet-B2** (pretrained on ImageNet) using the [`timm`](https://github.com/huggingface/pytorch-image-models) library. EfficientNet-B2 balances computational efficiency with strong feature extraction — ideal for a 397-class classification task.

### Pipeline Summary

```
Raw Images (62K+)
    │
    ▼
Pre-resize to 224×224 (JPEG, quality=90)
    │
    ▼
Train/Val Split (90/10, stratified)
    │
    ▼
Data Augmentation
  ├── Random Horizontal Flip
  └── Color Jitter (brightness, contrast, saturation, hue)
    │
    ▼
EfficientNet-B2 (pretrained, classifier head replaced)
    │
    ▼
Training (30 epochs, OneCycleLR, AMP, Label Smoothing)
    │
    ▼
TTA Inference (horizontal flip averaging)
    │
    ▼
Submission CSV
```

### Key Techniques

| Technique | Details |
|---|---|
| **Transfer Learning** | EfficientNet-B2 pretrained on ImageNet |
| **Label Smoothing** | `ε = 0.1` to reduce overconfidence |
| **Mixed Precision (AMP)** | `torch.amp.autocast` for faster training on GPU |
| **OneCycleLR Scheduler** | Max LR = 3e-4, warm-up for 10% of training |
| **Test-Time Augmentation** | Horizontal flip averaging for more robust predictions |
| **Pre-resizing** | Images resized to 224×224 upfront to eliminate I/O bottleneck |
| **Stratified Split** | 90/10 train/val split preserving class distribution |

---

## 📊 Results

### Training Progression

| Epoch | Train Acc | Val Acc | F1 Macro | F1 Weighted |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 11.38% | 30.57% | 0.1071 | 0.2133 |
| 5 | 87.90% | 63.88% | 0.5609 | 0.6296 |
| 10 | 98.80% | 65.73% | 0.5834 | 0.6489 |
| 15 | 99.68% | 66.69% | 0.6003 | 0.6606 |
| 20 | 99.95% | 67.58% | 0.6137 | 0.6696 |
| **22** | **99.99%** | **68.30%** | **0.6176** | **0.6761** |

> **Best Validation Accuracy: 68.30%** (Epoch 22)

---

## 📂 Repository Structure

```
alrIEEEna26_ML_Challenge/
│
├── README.md                  # This file
├── .gitignore                 # Git ignore rules
├── notebook.ipynb             # Full training & inference pipeline
│
└── ML FINAL DATASET/         # Dataset directory (not tracked in git)
    ├── readme.md              # Dataset description & submission guidelines
    ├── TRAIN.csv              # Training labels (37,287 samples)
    ├── TEST.csv               # Test images  (24,858 samples)
    └── images/                # All 62,145 images (train + test)
```

> ⚠️ **Note:** The dataset (`ML FINAL DATASET/`) is **not included** in this repository due to its size (~several GB of images). See the [Dataset](#-dataset) section below for how to obtain it.

---

## 🗂️ Dataset

The dataset was provided via [Kaggle](https://www.kaggle.com/datasets/ieeesbgehu/alrieeena26-ml-challenge-by-ieee-sb-gehu) as part of the competition.

| Split | Samples | Columns |
|---|---|---|
| **Train** | 37,287 | `IMAGE`, `LABEL` |
| **Test** | 24,858 | `IMAGE` |
| **Classes** | 397 | Integer labels |
| **Total Images** | 62,145 | `.jpg` format |

### How to Get the Dataset

1. Download from [Kaggle](https://www.kaggle.com/datasets/ieeesbgehu/alrieeena26-ml-challenge-by-ieee-sb-gehu)
2. Extract and place the contents in the `ML FINAL DATASET/` directory at the project root
3. Your directory tree should match the structure shown [above](#-repository-structure)

---

## ⚙️ Hyperparameters

```python
IMG_SIZE     = 224
BATCH_SIZE   = 64
NUM_WORKERS  = 2
EPOCHS       = 30
LR           = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.1
SEED         = 42
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended)

### Installation

```bash
pip install torch torchvision timm tqdm scikit-learn pandas pillow
```

### Run the Notebook

1. **On Kaggle (recommended)**  
   Upload `notebook.ipynb` to Kaggle, attach the [competition dataset](https://www.kaggle.com/datasets/ieeesbgehu/alrieeena26-ml-challenge-by-ieee-sb-gehu), enable GPU, and run all cells.

2. **Locally**  
   - Download the dataset and place it under `ML FINAL DATASET/`
   - Update the path constants in the first code cell to point to your local paths
   - Run the notebook with Jupyter

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| [PyTorch](https://pytorch.org/) | Deep learning framework |
| [timm](https://github.com/huggingface/pytorch-image-models) | Pre-trained model zoo (EfficientNet-B2) |
| [scikit-learn](https://scikit-learn.org/) | Metrics (F1 Score, Accuracy) & train/val split |
| [Pandas](https://pandas.pydata.org/) | CSV handling & data manipulation |
| [Pillow](https://python-pillow.org/) | Image loading & resizing |
| [tqdm](https://tqdm.github.io/) | Progress bars |

---

## 👥 Team

| Member | Role |
|---|---|
| **Team Coders Creed (G506/1)** | Full pipeline — data preprocessing, model training, inference |

---

## 📄 License

This project was developed as part of the **alrIEEEna'26 ML Challenge** by IEEE SB GEHU Dehradun. The dataset is property of the competition organizers.

---

<p align="center">
  <sub>Built with ❤️ for alrIEEEna'26 · IEEE SB GEHU Dehradun</sub>
</p>
