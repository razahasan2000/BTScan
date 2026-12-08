# BTScan Methodology Documentation

## Overview

BTScan (BrainTechScan) is a hybrid tri-modal deep learning framework for brain tumor MRI classification. The model integrates three backbone architectures with a novel SF-1 Spatial Fusion layer to preserve spatial topology for Explainable AI (XAI) analysis.

## Architecture

### Backbone Networks

| Backbone | Features | Output Channels | Spatial Resolution | Role |
|----------|----------|-----------------|-------------------|------|
| Swin Transformer (tiny) | Shifted-window self-attention | 768 | 7×7 | Global context |
| ResNet-50 | Residual connections | 2,048 | 7×7 | Hierarchical spatial features |
| EfficientNet-B3 | Compound scaling | 384 | 7×7 | Fine-grained textural features |

### SF-1 Spatial Fusion Layer

The SF-1 layer preserves spatial topology during feature fusion:

1. **Feature Extraction**: Extract features from final stages of each backbone
2. **Spatial Alignment**: Bilinear interpolation to 7×7 resolution
3. **Channel Concatenation**: Concatenate to form 3,200-channel tensor
4. **1×1 Convolution**: Learnable fusion to 512 channels
5. **Classification**: Adaptive pooling + Linear layers

### Mathematical Formulation

Spatial fusion operation:

$$F_{fused}(i, j) = \text{Conv}_{1\times1}\left(\text{Concat}\left(\uparrow F_{Swin}(i,j), \uparrow F_{ResNet}(i,j), \uparrow F_{Eff}(i,j)\right)\right)$$

Where $\uparrow$ denotes bilinear interpolation to 7×7 resolution.

XAI Consensus Score:

$$C = \alpha \cdot \bar{R} + (1-\alpha) \cdot \bar{S}$$

Where $\alpha=0.5$, $\bar{R}$ = mean pairwise Pearson correlation, $\bar{S}$ = mean pairwise SSIM.

Inter-Method Region-Based Concordance (primary measure):

Each attribution map is normalised to [0,1] and binarised at 20% of its maximum. Pairwise IoU and Dice are computed across all 6 method pairs.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 |
| Batch Size | 16 (released `train_model.py` + revised verified runs); evaluation 16 |
| Epochs | 50 (main); revised-paper ablation uses identical cached-feature budget across configs/seeds) |
| Scheduler | ReduceLROnPlateau (factor=0.1, patience=5) |
| Loss | Cross-Entropy with label smoothing 0.1 |
| Backbone Strategy | Frozen (pretrained weights fixed) |

## Data Preprocessing

| Step | Parameter |
|------|-----------|
| Resize | 224×224 |
| Normalization | ImageNet mean/std (0.485, 0.456, 0.406 / 0.229, 0.224, 0.225) |
| Augmentation | Rotation ±10°, horizontal flip, color jitter |
| Skull Stripping | Not applied |
| Deduplication | not performed by released `train_model.py`; revised-paper near-duplicate reduction documented separately; no patient-level guarantee |

## Evaluation Metrics

- Weighted Accuracy
- Weighted F1-Score
- Per-class Precision, Recall
- MCC, Cohen's Kappa
- ECE (Expected Calibration Error)
- 95% Bootstrap CIs (1000 iterations)
- **XAI Consensus Score (C)**
- **Inter-Method Region-Based IoU / Dice** (primary XAI concordance)

## Ablation Study Results (verified Round 2; cached frozen-backbone features; full test n=1,311; 3 seeds; identical protocol; relative comparison)

| Configuration | 3-seed acc. | F1-macro | Params total / trainable / frozen (M) |
|---------------|-------------|----------|----------------------------------------|
| **Full SF-1** | 93.82 ± 0.23% | 0.916 | 62.90 / 1.77 / 61.13 |
| `sf1` vs `concat_1x1` | bit-identical; same code path | identical | identical |
| Concat + GAP | 92.58 ± 0.42% | 0.922 | 61.95 / 0.82 / 61.13 |
| Concat + flatten | 97.20 ± 0.31% | n/a in summary | 101.27 / 40.14 / 61.13 |
| Attention Fusion | 97.64 ± 0.33% | 0.962 | 102.92 / 41.79 / 61.13 |
| w/o EfficientNet-B3 | 95.09 ± 0.29% | 0.929 | 52.60 / 1.57 / 51.03 |
| w/o Swin | 88.99 ± 0.54% | 0.876 | 34.99 / 1.38 / 33.61 |
| w/o ResNet-50 | 90.69 ± 0.74% | 0.891 | 38.34 / 0.72 / 37.62 |
| Swin Only | 92.52 ± 1.40% | 0.858 | 28.04 / 0.53 / 27.52 |
| ResNet-50 Only | 90.44 ± 0.89% | 0.847 | 24.69 / 1.18 / 23.51 |
| EfficientNet-B3 Only | 80.32 ± 1.13% | 0.790 | 10.43 / 0.33 / 10.10 |

**Full test accuracy (1,311 images; original released checkpoint):** **93.44%** (95% CI: [92.6%, 94.3%]); verified weighted F1 **0.933**; MCC **0.9123**; Kappa **0.9118**. Params verified per config in `results/round2_verified/model_params.json`. Earlier n=100 values + 148.2M/145M/110M/80.4M + old key findings are superseded.

### Full-model multi-seed reliability (image pipeline; full test; one fixed stratified split; 3 seeds; identical protocol)

- Seed 42: 93.90%; Seed 123: 94.36%; Seed 2026: 93.90%
- Mean ± SD: **94.05 ± 0.26%**; 95% CI ± 0.30%; 3-seed majority vote 94.20%; released checkpoint 93.44%
- Label smoothing 0.1; AdamW; 50 epochs; batch size 16; frozen backbones; only SF-1 + classifier trained

### Key Findings (corrected, verified)

1. **SF-1 spatial fusion** enables a shared 7x7 grid for multi-method attribution; it does **not** improve accuracy or inter-method concordance over simple concat in the controlled cached-feature ablation.
2. **No configuration is significantly better than Full SF-1** in paired tests after capacity consideration; no SF-1 accuracy/concordance improvement.
3. **Concordance is architecture-invariant and not accuracy-aligned**; inter-method IoU varies without tracking accuracy; re-training variation matters.
4. **Attention + concat_flatten can reach higher accuracy but are confounded** by trainable capacity; not evidence of SF-1 superiority; Attention fusion is a separate configuration with verified higher accuracy in this cached-feature setting.
5. **`sf1` and `concat_1x1` are bit-identical** in released `SpatialHybridModel`; report as implementation equivalence, not a variant comparison.
6. **Claims removed:** no "leakage-free"; no SF-1 accuracy improvement; no SF-1 XAI improvement; no anatomical/causal/faithfulness validation; no clinical utility.

## XAI Consensus Analysis (n=100 tumour-class test images, seed 42)

### Consensus Metrics (REAL model attributions)

1. **XAI Consensus Score (C)**: C = 0.5·R̄ + 0.5·S̄
   - **Measured value: C = 0.116 (95% CI: 0.111–0.122, bootstrap 1000 iterations)**
   - R̄ = 0.0479 ± 0.0553, S̄ = 0.1848 ± 0.0271 (unrounded)
   - C was 0.117 for correctly classified cases (n=91) and 0.108 for incorrect (n=9) — no association with decision correctness.

2. **Inter-Method Region-Based Overlap** (primary concordance measure):
   - **Mean IoU = 0.192 ± 0.061**, Dice = 0.258 ± 0.070
   - **Grad-CAM vs. LIME IoU = 0.665 ± 0.154** (strongest pair)
   - Occlusion is intermediate (~0.21 against each)
   - Pixel-gradient Saliency is spatially uncorrelated with region-based methods (~0.025)

3. **XAI Agreement Rate** (thresholded): **Retired**
   - Threshold: Pearson r > 0.85 AND SSIM > 0.60
   - On real attributions: **0 of 100 images** met this criterion under every reading tested
   - The metric is retired rather than re-thresholded.

### Pairwise Correlations (whole-map, real attributions)

| Method | Grad-CAM | Saliency | Occlusion | LIME |
|--------|----------|----------|-----------|------|
| Grad-CAM | 1.000 | 0.051 | 0.211 | 0.032 |
| Saliency | 0.051 | 1.000 | 0.019 | −0.040 |
| Occlusion | 0.211 | 0.019 | 1.000 | 0.014 |
| LIME | 0.032 | −0.040 | 0.014 | 1.000 |

> **Correction**: Previous versions reported C = 0.7458 and agreement rate = 96.4%. Those values were produced by a synthetic heatmap generator and are **withdrawn**. All values above are recomputed from real Grad-CAM, Saliency, Occlusion, and LIME gradients on real test images.

## Limitations

1. Patient-level data leakage cannot be guaranteed (and patient-level independence cannot be verified) (no patient IDs in source dataset)
2. Test set class distribution differs from full dataset (No Tumor test 30.9%; full dataset 28.5%; remote earlier said 31% vs 15%)
3. XAI consistency (inter-method agreement) does **not** establish clinical validity
4. No ground-truth segmentation masks available in Kaggle dataset
5. Model operates on 2D slices, not 3D volumes
6. Statistical significance not achieved vs. baselines (p > 0.05, McNemar's test)

## References

See the paper references for detailed citations.

## Round 2 verified corrections (repo sync; no reviewer comments)

- **Clinical NPV**: earlier **99.89%** was wrong for the verified task. Binary tumour-positive NPV = TN/(TN+FN) = **404/434 = 93.1%**; NoTumor recall / specificity for tumour = **99.75%**; tumour sensitivity = **96.69%**; PPV = **0.9989**; 30 missed tumours (28 meningioma); 1 false positive. NoTumor recall for NoTumor-as-positive 99.89% in `results/xai...` must not be confused with corrected binary tumour-positive NPV.
- **Calibration**: ECE fixed-15 **0.0292**; ECE adaptive-15 **0.0230**; Brier multiclass mean per class **0.0245**; Brier top-1 **0.0483**; remote earlier ECE 0.0531 superseded.
- **Data integrity**: NOT "leakage-free"; no patient-level independence; no unverified pHash/SSIM + 70/15/15 in released training; verified Kaggle Training 5,712 + Testing 1,311; total 7,023.
- **Title/novelty**: title corrected; SF-1 contribution is spatially-preserved 7x7 fusion enabling multi-method attribution comparison on a common grid; **not** accuracy/anatomical/causal/faithfulness improvement.
- **XAI**: explanation **consistency**, not clinical validity; verified C=0.116; mean inter-method IoU=0.192; Dice=0.258; Grad-CAM vs LIME IoU=0.665; separate recomputation also reports Grad-CAM-LIME IoU@0.2=0.6391 + mean 0.188 in Round 2 `figure11_regenerated_metrics.json`, while released paper uses its verified `results/xai_consensus_results.json`; pixel Saliency spatially uncorrelated; no ground-truth masks; no faithfulness clinical claims. Faithfulness/sanity checks are weak/negative where executed, not established.
- **Params**: Full SF-1 verified 62.90M total / 1.77M trainable / 61.13M frozen; stale 148.2M / 145M / 110M / 80.4M figures superseded; EfficientNet-B3 `features_only[-1]` = 384 ch @ 7x7; total input channels 3,200.
- **Ablation**: `sf1` and `concat_1x1` bit-identical same code path; no SF-1 accuracy/concordance improvement over simple concat after capacity; Attention/flatten higher accuracy confounded by trainable capacity; concordance architecture-invariant + not accuracy-aligned; cached-feature ablation not end-to-end retraining.
- **Threshold 0.85**: criterion = 100% sensitivity (0 FN) on validation, not "optimal", not test-tuned.
- **McNemar / OR**: verify counts + direction + which test; no stale 99.89 OR etc. Hybrid-vs-self sanity b01=b10=0 p=1 OR=1 not evidence; paired tests vs baselines p>0.05 non-significant; no unsupported odds ratios.
- **Repo hygiene**: Round 1 untouched; repo sync excludes reviewer comments, response letter, audit working notes, revision-history reviewer responses, raw reviewer files.
