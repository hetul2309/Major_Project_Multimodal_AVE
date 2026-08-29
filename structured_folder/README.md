# Analyzing Robustness of Video Recognition Models against CAM-Guided Adversarial Masking

**MTech Minor Project — Dhirubhai Ambani University**  
**Author:** Hetul Kadiya | **Supervisor:** Dr. Shruti Bhilare

---

## Overview

This project investigates the robustness and interpretability of deep video recognition models through a unified pipeline that combines Grad-CAM based interpretability, CAM-guided masking, FGSM adversarial attacks, and adversarial training. The framework answers two core questions simultaneously — where is the model looking, and how vulnerable is that region to adversarial attacks — and then evaluates whether adversarial training can reduce that vulnerability.

---

## Repository Structure

```
.
├── main.ipynb                        # Full pipeline including adversarial training
├── main_standard_only.ipynb          # Standard training pipeline only
├── comparison-notebook.ipynb         # Inference aggregation method comparison (Mean vs CAM-weighted)
├── multimodal-resnet18.ipynb         # Multimodal training and modality-erasure evaluation
├── README.md
├── requirements.txt
├── Research_Paper.pdf
│
├── src/
│   ├── dataset.py                    # Video loading, frame extraction, dataloaders
│   ├── model.py                      # ResNet18 architecture, save/load checkpoint
│   ├── train.py                      # Standard training loop and history plotting
│   ├── gradcam.py                    # Grad-CAM computation and visualization
│   ├── masking.py                    # CAM-guided masking strategies
│   ├── attacks.py                    # FGSM adversarial attack and visualization
│   ├── evaluate.py                   # ASR, confidence, PSNR/SSIM evaluation
│   ├── adversarial_train.py          # Adversarial training loop and comparison
│   ├── audio_dataset.py              # Audio spectrogram extraction, matching, dataloaders
│   ├── av_model.py                   # Multimodal ResNet18 model construction
│   └── inference.py                  # Frame inference and prediction aggregation (Mean/CAM-weighted)
│
├── results_full_pipeline/            # Results from main.ipynb (full pipeline)
│   ├── figures/
│   │   ├── accuracy_curves.png
│   │   ├── adv_training_accuracy.png
│   │   ├── adv_training_loss.png
│   │   ├── attack_success_rate_clean.png
│   │   ├── attack_success_rate_adv.png
│   │   ├── cam_guided_masking.png
│   │   ├── gradcam_overlay.png
│   │   ├── frame_importance.png
│   │   ├── fgsm_attack.png
│   │   ├── perturbation_magnitude.png
│   │   ├── confidence_vs_cases.png
│   │   ├── confidence_drop_vs_cases.png
│   │   ├── adv_model/                # Adversarially trained model figures
│   │   └── comparison_plots/         # Side-by-side comparison figures
│   └── metrics/
│       ├── clean_training_history.csv
│       ├── adv_training_history.csv
│       ├── robustness_results.csv
│       ├── asr_clean.csv
│       ├── asr_adv.csv
│       ├── comparison_results.csv
│       ├── comparison_asr.csv
│       ├── comparison_perceptual.csv
│       └── adv_model/
│
├── results_standard_model/           # Results from main_standard_only.ipynb
│   ├── figures/
│   └── metrics/
│
└── comparison_results/               # Results from comparison-notebook.ipynb
    ├── figures/
    │   ├── accuracy_curves.png
    │   ├── loss_curves.png
    │   ├── approach_comparison.png
    │   ├── case_breakdown_pie.png
    │   └── cam_weighted_frames.png
    └── metrics/
        ├── training_history.csv
        ├── approach1_results.csv
        ├── approach2_results.csv
        ├── approach_comparison.csv
        └── case_breakdown.csv
```

---

## Pipeline — main.ipynb (14 Phases)

```
UCF101 Videos
     ↓
Phase 1  — Dataset Preparation (12 frames per video, uniform sampling)
     ↓
Phase 2  — Standard Model Training (ResNet18, pretrained ImageNet, 5 epochs)
     ↓
Phase 3  — Single Video Inference
     ↓
Phase 4  — Grad-CAM Visualization (per-frame importance scoring)
     ↓
Phase 5  — CAM-Guided Masking (important / non-important regions)
     ↓
Phase 6  — FGSM Adversarial Attack (epsilon = 0.03)
     ↓
Phase 7  — Robustness Evaluation — Standard Model (4 cases)
     ↓
Phase 8  — Attack Success Rate — Standard Model (6 epsilon values, 100 videos)
     ↓
Phase 9  — Adversarial Training (mixed clean + adversarial loss, 5 epochs)
     ↓
Phase 10 — Single Video Inference — Adversarially Trained Model
     ↓
Phase 11 — FGSM Attack on Adversarially Trained Model
     ↓
Phase 12 — Robustness Evaluation — Adversarially Trained Model
     ↓
Phase 13 — Attack Success Rate — Adversarially Trained Model
     ↓
Phase 14 — Side-by-Side Comparison — Standard vs Adversarially Trained Model
```

---

## Supplementary Notebooks

### 1. Inference Aggregation Comparison — [comparison-notebook.ipynb](file:///c:/Users/Hetul/Desktop/HK/DAU/Major_Project/structured_folder/comparison-notebook.ipynb)
This notebook compares two different temporal aggregation methods for standard ResNet18 model predictions on UCF101:
* **Approach 1 (Contiguous + Mean)**: Selects a random contiguous window of 12 frames and averages the class predictions.
* **Approach 2 (Uniform Stride + CAM-Weighted)**: Uniformly samples 12 frames across the entire video (similar to TSN) and aggregates predictions using a CAM-weighted average (giving higher weight to frames with more active visual saliency).

Detailed results and comparisons are saved under the [comparison_results/](file:///c:/Users/Hetul/Desktop/HK/DAU/Major_Project/structured_folder/comparison_results) folder.

### 2. Multimodal Audio-Visual Model — [multimodal-resnet18.ipynb](file:///c:/Users/Hetul/Desktop/HK/DAU/Major_Project/structured_folder/multimodal-resnet18.ipynb)
This notebook explores multimodal action recognition on UCF101 using a late-fusion model (Visual ResNet18 branch + Audio CNN branch). It replicates the modality-erasure evaluation structure:
* **Audio + Video**: Both modalities active.
* **Video Only**: Visual branch only (audio input zeroed out).
* **Audio Only**: Audio branch only (visual input zeroed out).

---

## Results

### Standard Model Training (ResNet18, 5 epochs, UCF101)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|-----------|-----------|----------|---------|
| 1 | 0.8668 | 79.74% | 0.5207 | 85.54% |
| 2 | 0.3494 | 90.39% | 0.4271 | 87.88% |
| 3 | 0.2687 | 92.15% | 0.3932 | 88.92% |
| 4 | 0.2317 | 93.09% | 0.3689 | **89.49%** |
| 5 | 0.2054 | 93.87% | 0.3736 | 89.30% |

Best validation accuracy: **89.49%** at epoch 4

---

### Robustness Evaluation — Standard Model (single video)

| Case | Predicted Class | Confidence | Confidence Drop | Changed |
|------|----------------|------------|-----------------|---------|
| Original | ApplyEyeMakeup | 0.9625 | 0.0000 | False |
| Adversarial | BabyCrawling | 0.6666 | 0.2959 | True |
| Important masked | Haircut | 0.3954 | 0.5672 | True |
| Important masked + adversarial | BabyCrawling | 0.7496 | 0.2129 | True |

---

### Adversarial Training (5 epochs)

| Epoch | Train Clean Acc | Train Adv Acc | Val Clean Acc | Val Adv Acc |
|-------|----------------|---------------|---------------|-------------|
| 1 | 69.26% | 11.57% | 68.41% | 11.13% |
| 2 | 78.99% | 17.46% | 68.44% | 13.99% |
| 3 | 80.68% | 19.50% | 72.62% | 14.19% |
| 4 | 81.46% | 20.62% | 71.62% | **15.17%** |
| 5 | 82.17% | 21.31% | 71.91% | 14.40% |

Accuracy-Robustness Tradeoff: **16.87%** clean accuracy drop in exchange for adversarial robustness gains.

---

### Attack Success Rate Comparison (100 videos)

| Epsilon | Standard Model ASR | Adv Trained Model ASR | ASR Drop |
|---------|-------------------|----------------------|----------|
| 0.01 | 99.00% | 70.27% | 28.73% |
| 0.02 | 100.00% | 10.81% | **89.19%** |
| 0.03 | 100.00% | 13.51% | **86.49%** |
| 0.05 | 100.00% | 39.19% | 60.81% |
| 0.07 | 100.00% | 71.62% | 28.38% |
| 0.10 | 100.00% | 95.95% | 4.05% |

Average ASR drop across all epsilon values: **49.61%**

---

### Perceptual Quality Comparison

| Metric | Standard Model | Adversarially Trained Model |
|--------|---------------|----------------------------|
| Average PSNR | 31.0013 dB | 31.0011 dB |
| Average SSIM | 0.7508 | 0.7504 |

---

## Key Findings

- ResNet18 achieves **89.49% validation accuracy** on UCF101 after 5 epochs of transfer learning
- Grad-CAM correctly localizes semantically meaningful regions — the important masked region alone shifts confidence significantly, confirming attribution quality
- The standard model is highly vulnerable to FGSM — ASR reaches **99% at epsilon 0.01** and **100% for all epsilon >= 0.02**
- Adversarial training reduces ASR dramatically in the low-epsilon regime — from 100% down to **10.81% at epsilon 0.02** and **13.51% at epsilon 0.03**
- The accuracy-robustness tradeoff is clearly demonstrated — adversarial training costs **16.87%** in clean accuracy but provides substantial robustness at small perturbation budgets where attacks are most dangerous
- PSNR and SSIM remain nearly identical between both models, confirming that perceptual distortion introduced by FGSM is independent of the defense strategy

---

## Dataset

This project uses the **UCF101** dataset — 101 human action categories with 13,320 video clips.

- On **Kaggle**: add the UCF101 dataset by [pevogam](https://www.kaggle.com/datasets/pevogam/ucf101) as a notebook input. The `DATASET_PATH` constant in `src/dataset.py` points to the correct Kaggle path automatically.
- For **local** use: download UCF101 and update `DATASET_PATH` in `src/dataset.py` to your local path.

---

## How to Run on Kaggle

**Step 1:** Create a new Kaggle notebook and add two input datasets:
- UCF101 dataset by pevogam
- A dataset containing all files from the `src/` folder

**Step 2:** In the first cell, update `src_base` to match your dataset path:

```python
src_base = "/kaggle/input/your-dataset-name/"
```

**Step 3:** Enable GPU via Settings > Accelerator > GPU T4 x2

**Step 4:** Run all cells in order. The notebook will run all 14 phases and save all outputs to `/kaggle/working/results/`

**Step 5:** The last cell creates `all_results.zip` for single-file download from the Kaggle output panel

---

## How to Run Locally

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
pip install -r requirements.txt
```

Update `DATASET_PATH` in `src/dataset.py` to your local UCF101 directory, then open and run `main.ipynb` in Jupyter.

---

## Dependencies

| Library | Purpose |
|---------|---------|
| PyTorch | Model training and inference |
| torchvision | ResNet18 pretrained weights |
| OpenCV | Video decoding and frame extraction |
| scikit-image | PSNR and SSIM computation |
| matplotlib | All visualizations |
| pandas | Metrics tables and CSV output |
| tqdm | Progress bars |
| numpy | Array operations |

---

## Paper

The accompanying IEEE-format research paper is available as `Research_Paper.pdf`. The LaTeX source is available on request.

---

## License

This project is for academic research purposes.
