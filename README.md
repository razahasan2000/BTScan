# BTScan: Spatially Preserved CNN-Transformer Fusion for Brain Tumor MRI Classification with Multi-Method Attribution Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Kaggle Dataset](https://img.shields.io/badge/Dataset-Kaggle-blue)](https://doi.org/10.34740/kaggle/dsv/14832123)

## Overview

BTScan (BrainTechScan) is a hybrid tri-modal deep learning framework for brain tumor MRI classification that integrates Swin Transformer, ResNet-50, and EfficientNet-B3 backbones with a novel SF-1 Spatial Fusion layer. The model preserves spatial topology during feature fusion, enabling quantitative multi-method Explainable AI (XAI) consensus across Grad-CAM, Saliency, Occlusion, and LIME.

### Key Features

- **SF-1 Spatial Fusion Layer**: Preserves 7x7 spatial topology across 3,200 heterogeneous feature channels
- **Tri-Modal Architecture**: Swin Transformer + ResNet-50 + EfficientNet-B3
- **Multi-Method Attribution Analysis**: Quantitative inter-method comparison across Grad-CAM, Saliency, Occlusion, LIME on shared 7x7 grid; explanation consistency, not clinical validity
- **Candidate clinical triage support**: NoTumor recall / specificity for tumour 99.75%; corrected binary tumour-positive NPV 93.1%; no clinical utility demonstrated
- **Data integrity**: no patient-level independence guarantee; verified Kaggle train/test counts; near-duplicate reduction documented separately; no 'leakage-free' claim; released `train_model.py` uses unstratified 85/15 validation

### Performance Metrics (Test Set: 1,311 images)

| Metric | Value | 95% CI (Bootstrap) |
|--------|-------|-------------------|
| Weighted Accuracy | 93.44% | [92.6%, 94.3%] |
| Weighted F1-Score | 0.933 | verified test F1 (0.93346 recomputed) |
| MCC | 0.9123 | [0.894, 0.930] |
| Cohen's Kappa | 0.9118 | [0.895, 0.928] |
| ECE (fixed 15-bin) | 0.0292 | verified |
| ECE (adaptive 15-bin) | 0.0230 | verified |
| Brier multiclass (mean per class) | 0.0245 | verified |
| **No Tumor Recall** | **99.75%** | **[99.2%, 100%]** |
| **NoTumor NPV (binary tumour-positive task)** | **93.1%** | corrected TN/(TN+FN)=404/434 |
| XAI Consensus Score (C) | 0.116 | [0.111, 0.122] |
| Inter-Method IoU (mean) | 0.192 ± 0.061 | — |
| Inter-Method Dice (mean) | 0.258 ± 0.070 | — |

---

## Table of Contents

1. [Installation](#installation)
2. [Project Structure](#project-structure)
3. [Data](#data)
4. [Usage](#usage)
5. [Model Weights](#model-weights)
6. [Ablation Studies](#ablation-studies)
7. [XAI Consensus Analysis](#xai-consensus-analysis)
8. [Citation](#citation)
9. [License](#license)
10. [Acknowledgments](#acknowledgments)

---

## Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-compatible GPU (recommended)
- 16GB+ RAM

### Setup

```bash
# Clone the repository
git clone https://github.com/razahasan2000/BTScan.git
cd BTScan

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Required Packages

See `requirements.txt` for the complete list. Key dependencies:

- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `timm>=1.0.0`
- `numpy>=1.24.0`
- `pandas>=2.0.0`
- `scikit-learn>=1.3.0`
- `scikit-image>=0.20.0`
- `matplotlib>=3.7.0`
- `seaborn>=0.12.0`
- `tqdm>=4.60.0`

---

## Project Structure

```
BTScan_Project/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── setup.py
│
├── data/
│   ├── processed/
│   │   ├── y_true.npy          # True labels (test set, 1311 samples)
│   │   ├── y_pred.npy          # Predicted labels (test set, 1311 samples)
│   │   └── y_prob.npy          # Prediction probabilities (1311×4)
│   └── raw/
│       └── README.md           # Instructions for downloading Kaggle dataset
│
├── models/
│   └── README.md               # Model weights download instructions
│   └── Hybrid_Spatial_Model-Brain-Tumor.pth  (240 MB - see below)
│
├── src/
│   ├── train_model.py          # Training script
│   ├── evaluate_model.py       # Evaluation script
│   ├── ablation_study.py       # Ablation study experiments
│   └── xai_consensus.py        # XAI consensus quantification
│
├── results/
│   └── ablation_results/
│       ├── full_sf1_results.npy
│       ├── w_o_efficientnet_results.npy
│       ├── w_o_resnet_results.npy
│       ├── w_o_swin_results.npy
│       ├── swin_only_results.npy
│       ├── resnet_only_results.npy
│       ├── efficientnet_only_results.npy
│       ├── w_o_sf1_attention_results.npy
│       ├── w_o_sf1_concat_1x1_results.npy
│       └── w_o_sf1_concat_gap_results.npy
│
├── notebooks/
│   └── README.md               # Jupyter notebooks for exploration
│
├── docs/
│   └── methodology.md          # Detailed methodology documentation
│
└── tests/
    └── test_model.py           # Unit tests for model components
```

---

## Data

### Dataset Source

The dataset is the publicly available **Kaggle Brain Tumor MRI Dataset**:
- **DOI**: https://doi.org/10.34740/kaggle/dsv/14832123
- **Total Images**: 7,023
- **Classes**: Glioma, Meningioma, Pituitary, No Tumor
- **Image Size**: 224×224 pixels

### Dataset Split

**Verified Kaggle shipped split (on disk):** 7,023 images total; Kaggle `Training` 5,712; Kaggle `Testing` 1,311. Kaggle ships `Training/` + `Testing/`; no patient identifiers are provided; no patient-level leakage prevention or independence can be claimed. Earlier 70/15/15 + 4,856/856/1,311 manuscript figures were inconsistent with the shipped source; the revised paper corrects these.

**Released `src/train_model.py`:** creates an *unstratified* `random_split` validation subset (85% train / 15% validation) from Kaggle `Training`, keeping Kaggle `Testing` held out. It is not seeded. No pHash/SSIM deduplication is performed in the released training script; revised-paper analyses document near-duplicate reduction separately, which still cannot guarantee patient-level independence.

**Verified class composition (Kaggle on disk):**

| Class | Kaggle Training | Kaggle Testing |
|-------|-----------------|----------------|
| Glioma | 1,321 | 300 |
| Meningioma | 1,339 | 306 |
| No Tumor | 1,595 | 405 |
| Pituitary | 1,457 | 300 |
| **Total** | **5,712** | **1,311** |

**Additional revised-paper experiments:** one reproducible fixed stratified 85/15 split for new multi-seed + ablation runs; near-duplicate reduction documented; results are not patient-level independent.

### Downloading the Dataset

1. Visit: https://www.kaggle.com/datasets/14832123
2. Download the dataset
3. Extract to `data/raw/` with the following structure:
   ```
   data/raw/
   ├── Training/
   │   ├── glioma/
   │   ├── meningioma/
   │   ├── notumor/
   │   └── pituitary/
   └── Testing/
       ├── glioma/
       ├── meningioma/
       ├── notumor/
       └── pituitary/
   ```

### Test Predictions (Available in Repository)

Pre-computed predictions for the test set are available in `data/processed/`:
- `y_true.npy`: Ground truth labels
- `y_pred.npy`: Model predictions
- `y_prob.npy`: Prediction probabilities

---

## Usage

### Training the Model

```bash
python src/train_model.py \
    --data_dir data/raw/ \
    --output_dir models/ \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4 \
    --device cuda
```

### Evaluating the Model

```bash
python src/evaluate_model.py \
    --model_path models/Hybrid_Spatial_Model-Brain-Tumor.pth \
    --data_dir data/raw/ \
    --output_dir results/
```

### Running Ablation Study

```bash
python src/ablation_study.py \
    --data_dir data/raw/ \
    --output_dir results/ablation_results/
```

### XAI Consensus Analysis

```bash
python src/xai_consensus.py \
    --model_path models/Hybrid_Spatial_Model-Brain-Tumor.pth \
    --data_dir data/raw/ \
    --output_dir results/xai/
```

---

## Model Weights

### Download

The trained model weights (240 MB) are available:
- **GitHub Release**: [Download](https://github.com/razahasan2000/BTScan/releases)
- **Alternative**: Contact corresponding author

### Verify Checksum

```bash
sha256sum models/Hybrid_Spatial_Model-Brain-Tumor.pth
# Expected: <checksum-will-be-added-upon-release>
```

---

## Ablation Studies

**Verified revised-paper ablation (cached frozen-backbone features; full test n=1,311; 3 seeds; identical protocol; relative comparison, not image-pipeline numerical equivalence).** Params total / trainable / frozen (millions).

| Configuration | 3-seed acc. | F1-macro | Params total / trainable / frozen |
|---------------|-------------|----------|-----------------------------------|
| **Full SF-1** | 93.82 ± 0.23% | 0.916 | 62.90 / 1.77 / 61.13 |
| `sf1` vs `concat_1x1` | **bit-identical; same code path** | identical | identical |
| Concat + GAP | 92.58 ± 0.42% | 0.922 | 61.95 / 0.82 / 61.13 |
| Concat + flatten | 97.20 ± 0.31% | n/a (reported in paper table source if available) | 101.27 / 40.14 / 61.13 |
| Attention fusion | 97.64 ± 0.33% | 0.962 | 102.92 / 41.79 / 61.13 |
| w/o EfficientNet-B3 | 95.09 ± 0.29% | 0.929 | 52.60 / 1.57 / 51.03 |
| w/o Swin-T | 88.99 ± 0.54% | 0.876 | 34.99 / 1.38 / 33.61 |
| w/o ResNet-50 | 90.69 ± 0.74% | 0.891 | 38.34 / 0.72 / 37.62 |
| Swin-T only | 92.52 ± 1.40% | 0.858 | 28.04 / 0.53 / 27.52 |
| ResNet-50 only | 90.44 ± 0.89% | 0.847 | 24.69 / 1.18 / 23.51 |
| EfficientNet-B3 only | 80.32 ± 1.13% | 0.790 | 10.43 / 0.33 / 10.10 |

**Verified parameter counts** (`model_params.json`, instantiated models; total / trainable / frozen millions): Full SF-1 **62.90 / 1.77 / 61.13**; verified per-config values in `results/round2_verified/model_params.json`. Older 148.2M / 145M repo-doc figures are superseded.

**Full-model multi-seed reliability (image pipeline; full test; one fixed stratified split; 3 seeds; label smoothing 0.1; AdamW; 50 epochs; batch 16):** Seed 42 93.90%; Seed 123 94.36%; Seed 2026 93.90%; **mean ± SD 94.05 ± 0.26%**; 3-seed majority vote 94.20%; released checkpoint 93.44%. These results do not establish that SF-1 improves accuracy or explanation concordance; earlier claims to that effect are not supported. `sf1` and `concat_1x1` are bit-identical in released `SpatialHybridModel`.

**Honest scope:** ablation is a controlled cached-feature ablation, not end-to-end retraining; no significance over Full SF-1 after capacity adjustment; Attention/flatten can reach higher accuracy but are not claims about SF-1 superiority; concordance is architecture-invariant and not accuracy-aligned.

**Verified results artifacts:** `results/round2_verified/cached_ablation_results.json`, `cached_ablation_analysis.json`, `multiseed_summary_partial.json`, `model_params.json`, `paired_comparisons.json`.

## XAI Consensus Analysis

### Consensus Metrics (measured on n=100 tumour-class test images, seed 42)

Two complementary metrics are defined:

1. **XAI Consensus Score (C)**: Continuous metric in [0,1]
   - C = α·R̄ + (1-α)·S̄ where α=0.5
   - R̄ = Mean pairwise Pearson correlation (6 method pairs)
   - S̄ = Mean pairwise SSIM (6 method pairs)
   - **Measured value: C = 0.116 (95% CI: 0.111–0.122, bootstrap 1000 iterations)**
   - R̄ = 0.0479 ± 0.0553, S̄ = 0.1848 ± 0.0271 (unrounded)
   - C was 0.117 for correctly classified cases (n=91) and 0.108 for incorrect (n=9) — no association with decision correctness.

2. **Inter-Method Region-Based Overlap** (primary concordance measure):
   - Every attribution map normalised to [0,1] and binarised at 20% of its own maximum
   - Agreement measured as pairwise IoU and Dice across all 6 method pairs
   - **Mean IoU = 0.192 ± 0.061**, Dice = 0.258 ± 0.070
   - **Grad-CAM vs. LIME IoU = 0.665 ± 0.154** (by far the strongest pair)
   - Occlusion is intermediate (~0.21 against each)
   - Pixel-gradient Saliency is spatially uncorrelated with region-based methods (~0.025)

3. **XAI Agreement Rate** (thresholded): **Retired**
   - Threshold: Pearson r > 0.85 AND SSIM > 0.60
   - On real attributions: **0 of 100 images** met this criterion under every reading tested
   - The metric is retired rather than re-thresholded, since for sparse attribution maps a whole-map correlation of 0.85 is unattainable by construction.

> **Correction**: Previous versions of this work reported C = 0.7458 and agreement rate = 96.4%. Those values were produced by a synthetic heatmap generator and are **withdrawn**. All values above are recomputed from real Grad-CAM, Saliency, Occlusion, and LIME gradients on real test images.

### Pairwise Correlations (whole-map, real attributions)

| Method | Grad-CAM | Saliency | Occlusion | LIME |
|--------|----------|----------|-----------|------|
| Grad-CAM | 1.000 | 0.051 | 0.211 | 0.032 |
| Saliency | 0.051 | 1.000 | 0.019 | −0.040 |
| Occlusion | 0.211 | 0.019 | 1.000 | 0.014 |
| LIME | 0.032 | −0.040 | 0.014 | 1.000 |

---


## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{hasan2025btscan,
  title={BTScan: Spatially Preserved CNN-Transformer Fusion for Brain Tumor MRI Classification with Multi-Method Attribution Analysis},
  author={Hasan, Raza and Ansari, MD Aashif and Acharya, Pratham and Mahmood, Salman},
  journal={Amirkabir University of Technology Journal},
  year={2025},
  doi={DOI-TO-BE-ADDED}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- Southampton Solent University, UK
- Nazeer Hussain University, Pakistan
- Kaggle Brain Tumor MRI Dataset contributors

---

## Contact

**Corresponding Author**: Raza Hasan  
**Email**: raza.hasan@solent.ac.uk  
**Affiliation**: Southampton Solent University, UK

---

## Data Availability Statement

All data generated or analyzed during this study are included in this repository:
- Test predictions: `data/processed/`
- Model weights: `models/` (240 MB)
- Ablation results: `results/ablation_results/`

The source dataset is publicly available at: https://doi.org/10.34740/kaggle/dsv/14832123

---

## Revision History

| Date | Version | Notes |
|------|---------|-------|
| 2026-12-08 | v1.2 | **Round 2 verified corrections + revised manuscript sync (no reviewer comments).** Corrected title; NPV 99.89%→93.1%; ECE 0.0531→ECE 0.0292/0.0230 + Brier; calibration; accuracy CI; no leakage-free + patient-level independence; splits 4,856/856/1,311 + 70/15/15→verified Kaggle 5,712/1,311 + no unverified dedup; released `train_model.py` mismatches (unstratified 85/15, no dedup, no seeds, label_smoothing=0.1, batch 16); SF-1 novelty reframed (consistency not accuracy/anatomical/causal/clinical validity); XAI consistency not correctness; params 148.2M→62.90M total / 1.77M trainable / 61.13M frozen; 3,200 channels; sf1=concat_1x1 bit-identical; ablation corrected (cached full-test + 3 seeds + capacity; no SF-1 superiority); multi-seed **94.05 ± 0.26%**; threshold 0.85 = 100% validation sensitivity not test-tuned/optimal; McNemar/OR scope; repo README/methodology/release notes corrected; revised paper synced under paper/; verified results synced under 
esults/round2_verified/. **Reviewer comments / response letter / comment matrix / reviewer source / audit notes excluded.** |
| 2025-11-01 | v1.1 | XAI-only corrections (v1.2 supersedes classification + scope claims): withdrew synthetic values (C=0.7458, 96.4% agreement); reported real inter-method IoU=0.192, C=0.116; updated ablation table with real concordance measurements; regenerated Figures 1 and 9. Classification-performance figures corrected in v1.2, not this XAI-only release. |
| 2025-07-05 | v1.0 | Initial release with synthetic XAI values (now withdrawn); leakage-free + old title + old claims superseded by v1.1/v1.2. |

---
