# Multimodal Robustness, Explainability, & Latent Flow Matching

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%20%7C%2012.1-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Distributed](https://img.shields.io/badge/Distributed-2x%20Tesla%20T4%20(DDP%2FAccelerate)-F9AB00?logo=googlecolab&logoColor=white)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Institution](https://img.shields.io/badge/Institution-Dhirubhai%20Ambani%20University%20(DAU)-800000)](https://www.dau.ac.in/)

> **Comprehensive Research Codebase, Theoretical Formulations, Adversarial Attack & Defense Pipelines, and Generative Model Reproductions.**  
> **Author:** [Hetul Kadiya](https://github.com/hetul2309) (M.Tech ICT / Research Scholar, Dhirubhai Ambani University, Gandhinagar, India)  
> **Faculty Advisor:** Dr. Shruti Bhilare (Professor, Dhirubhai Ambani University)  
> **Repository:** [`hetul2309/Major_Project_Multimodal_AVE`](https://github.com/hetul2309/Major_Project_Multimodal_AVE.git)

---

## Table of Contents

1. [Executive Summary & Research Trajectory](#executive-summary--research-trajectory)
2. [Complete Repository Architecture](#complete-repository-architecture)
3. [Module 1: Multimodal Audio-Visual Event (AVE) Robustness & Defense (CVPR 2021)](#module-1-multimodal-audio-visual-event-ave-robustness--defense-cvpr-2021)
   - [Problem Formulation & Dataset](#problem-formulation--dataset)
   - [Architectures & Fusion Strategies](#architectures--fusion-strategies)
   - [Cross-Modal Adversarial Attacks](#cross-modal-adversarial-attacks)
   - [Defense Mechanisms](#defense-mechanisms)
   - [Empirical Findings & Table Reproductions](#empirical-findings--table-reproductions)
4. [Module 2: Flow Matching in Latent Space (Dao et al., VinAI Research)](#module-2-flow-matching-in-latent-space-dao-et-al-vinai-research)
   - [Theoretical Foundations & Straight-Line Probability Paths](#theoretical-foundations--straight-line-probability-paths)
   - [Architecture: SD-VAE + DiT-L/2](#architecture-sd-vae--dit-l2)
   - [Distributed Training Setup (2x Tesla T4)](#distributed-training-setup-2x-tesla-t4)
   - [Adaptive ODE Integration (dopri5) & FID Evaluation](#adaptive-ode-integration-dopri5--fid-evaluation)
5. [Module 3: Adversarial Flow Matching (AdvFM)](#module-3-adversarial-flow-matching-advfm)
   - [Lookahead Velocity-Field Attacks on Continuous Normalizing Flows](#lookahead-velocity-field-attacks-on-continuous-normalizing-flows)
6. [Module 4: Cross-Modal Explainability & Sound-Source Localization](#module-4-cross-modal-explainability--sound-source-localization)
   - [10-Frame Visual Grad-CAM & 1D Acoustic Saliency](#10-frame-visual-grad-cam--1d-acoustic-saliency)
   - [Sound-Source Localization (SSL) Spatial Correspondence](#sound-source-localization-ssl-spatial-correspondence)
7. [Module 5: Minor Project Baseline - UCF-101 Action Recognition](#module-5-minor-project-baseline---ucf-101-action-recognition)
8. [Dataset Class Video Demos (sample_videos)](#dataset-class-video-demos-sample_videos)
9. [Quickstart & Reproduction Guide](#quickstart--reproduction-guide)
   - [Local Lab PC Setup](#1-local-lab-pc-setup)
   - [Kaggle Cloud Multi-GPU Setup](#2-kaggle-cloud-multi-gpu-setup-2x-tesla-t4)
   - [Running the Pipelines](#3-running-the-pipelines)
10. [Summary of Benchmark Results](#summary-of-benchmark-results)
11. [Citation & References](#citation--references)

---

## Executive Summary & Research Trajectory

Modern deep learning systems deployed in mission-critical environments increasingly rely on multimodal sensory inputs (e.g., synchronized audio-visual streams) and advanced continuous generative models (e.g., flow matching and diffusion transformers). However, integrating heterogeneous modalities introduces complex cross-modal attack surfaces, while continuous generative vector fields present novel trajectory vulnerabilities.

This repository encapsulates a progressive research trajectory spanning three interconnected pillars:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   RESEARCH TRAJECTORY                                       │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
                                                │
   ┌────────────────────────────────────────────┴────────────────────────────────────────────┐
   ▼                                            ▼                                            ▼
[ Pillar 1: Video Action Recognition ]   [ Pillar 2: Multimodal AVE Robustness ]  [ Pillar 3: Generative Latent Flow Matching ]
  • Dataset: UCF-101 (101 classes)         • Dataset: AVE (28 classes, 4,143 vids)  • Dataset: CelebA-HQ 256 (LMDB)
  • ResNet-18 temporal uniform sampling    • ResNet-18 (visual) + 1D-CNN (audio)    • SD-VAE latents (32×32×4, f=8)
  • Grad-CAM spatial heatmaps              • 5 Fusion types (Concat/Sum/Bilinear/   • DiT-L/2 Diffusion Transformer
  • FGSM perturbations (ε=0.03)              FiLM/Attention)                        • Straight-line ODE formulation
  • 4-case stress testing                  • FGSM, PGD, MIM multimodal attacks      • dopri5 adaptive Runge-Kutta 4(5) solver
  • Perceptual metrics:                    • Defenses: MinSim, ISTA sparse coding,  • Distributed DDP (2x Tesla T4 via Accelerate)
    PSNR = 31.00 dB, SSIM = 0.7498           CAM-Guided Adversarial Training        • AdvFM: Lookahead velocity-field attacks
```

### Key Questions Addressed:
1. **Does multimodal integration inherently strengthen robustness against adversarial manipulation?**  
   *Finding:* No. While joint audio-visual fusion elevates clean accuracy (e.g., **79.85%** vs unimodal audio **38.81%**), it creates cross-modal vulnerability transfer: attacking the visual stream collapses overall accuracy down to **11.69%**, exposing severe visual dominance.
2. **Can cross-modal attention and feature decoupling mitigate adversarial transfer?**  
   *Finding:* MinSim feature similarity minimization and ISTA memory bank sparse reconstruction provide structural decoupling, but reveal an intrinsic clean-versus-robust trade-off.
3. **How do Continuous Normalizing Flows (CNFs) perform in latent space, and are their velocity fields vulnerable?**  
   *Finding:* Flow matching in latent space (Dao et al., 2023) achieves straight-line probability paths with adaptive ODE sampling (dopri5 ~89 NFE, target FID 5.26), but lookahead velocity attacks (AdvFM) demonstrate that perturbing flow trajectory endpoints cascades along the vector field to induce misclassification and sample degradation.

---

## Complete Repository Architecture

```text
Major_Project/
├── README.md                                             # Master project documentation and summary (this file)
├── LICENSE                                               # MIT / Academic research license
├── .gitignore                                            # Git safeguards excluding raw datasets & checkpoints
│
├── Major_Project_Multimodal_AVE/                         # Primary Multimodal Research Tree
│   │
│   ├── Can audio-visual integration strengthen.../       # CVPR 2021 (Tian & Xu) Official Reproduction
│   │   ├── AV-Robustness-CVPR21-master/                  # Official codebase (arguments, datasets, nets, defenses)
│   │   │   ├── arguments.py                              # Hyperparameters & fusion configurations
│   │   │   ├── main_attack.py                            # White-box attack engine (FGSM, PGD)
│   │   │   ├── main_defense.py                           # ISTA memory bank & MinSim defense trainer
│   │   │   ├── nets/                                     # ResNet-18, 1D-CNN, Concat/Sum/Bilinear/FiLM/Attention
│   │   │   └── utils.py                                  # Evaluation, metrics, and data utilities
│   │   ├── paper_reproduction_kaggle.ipynb               # End-to-end Kaggle reproduction (Dual T4 AMP, Tables 1 & 3)
│   │   └── paper_reproduction_kaggle_overfitting.ipynb   # Overfitting analysis and ablation runs
│   │
│   ├── Flow_Matching_in_Latent_Space/                    # "Flow Matching in Latent Space" (Dao et al., VinAI 2023)
│   │   ├── flow_matching.pdf                             # Original research paper
│   │   ├── flow_matching_paper_reproduction_v1.ipynb     # Initial end-to-end reproduction notebook
│   │   ├── flow_matching_paper_reproduction_v2_claude.ipynb # Production Kaggle 2x T4 notebook (DDP, dopri5, FID)
│   │   ├── train_flow_latent.py                          # Training script with Accelerate/DDP support
│   │   ├── test_flow_latent.py                           # Single-GPU ODE sampling (dopri5, euler, rk4)
│   │   ├── test_flow_latent_ddp.py                       # Multi-GPU distributed sampling & FID engine
│   │   ├── models/                                       # DiT backbone architectures (DiT-S/2, DiT-B/2, DiT-L/2)
│   │   ├── datasets_prep/                                # LMDB dataset reader and CelebA-HQ converter
│   │   ├── sampler/                                      # ODE samplers and integration solvers
│   │   ├── pytorch_fid/                                  # Precomputed stats (celebahq_stat.npy) & FID evaluator
│   │   ├── test_args/celeb256_dit.txt                    # Official evaluation arguments
│   │   └── bash_scripts/                                 # Official run scripts (run.sh, run_test.sh)
│   │
│   ├── AdvFM/                                            # "AdvFM: Lookahead Velocity-Field Attacks" (CVPR 2026)
│   │   ├── flow_matching_attack.pdf                      # Research paper on continuous flow adversarial attacks
│   │   ├── advfm_reproduction_kaggle.ipynb               # Kaggle 2x T4 reproduction of Algorithm 1
│   │   └── advfm_reproduction_kaggle_v2.ipynb            # Resumable multi-GPU attack benchmark & lookahead ablation
│   │
│   ├── notebooks/                                        # AVE Experimental Pipelines & Evaluations
│   │   ├── after_major_summer_10epochs_local.ipynb       # Local Lab PC Pipeline (10 Epochs, Model Caching, Multithread)
│   │   ├── after_major_summer_5epochs_kaggle.ipynb      # Kaggle Cloud Pipeline (5 Epochs, Dual T4 DataParallel)
│   │   ├── after_major_summer_20epochs.ipynb.ipynb       # Extended 20-epoch convergence study
│   │   ├── CAM_implementation.ipynb                      # Cross-modal Grad-CAM & temporal saliency analysis
│   │   ├── result_image_generation.ipynb                 # High-resolution figure & 8-row temporal grid generator
│   │   └── results/                                      # Generated benchmark CSVs & figure artifacts
│   │       ├── table1.csv                                # Baseline multimodal performance metrics
│   │       ├── table3.csv                                # Adversarial robustness & defense comparisons
│   │       ├── attack_robustness.png                     # Perturbation sweep accuracy decay curves
│   │       └── sample*_10frames_visualization.png        # 8-row x 10-frame visual-acoustic attribution grids
│   │
│   ├── sample_videos/                                    # 28 Standalone Playable 10-Second MP4 Clips (1 per class)
│   ├── docs/                                             # Technical reports, LaTeX source, and references
│   │   ├── Major_Summer_Report.pdf                       # Comprehensive conference-style IEEE research report
│   │   ├── major_summer.tex                              # LaTeX source code for the summer research report
│   │   └── DUMIR... / MAiVAR... / Voice2Visage...        # Multimodal literature survey papers
│   ├── src/                                              # Modular source code (datasets, models, attacks)
│   └── data/                                             # Dataset splits (train_AVE.csv, val_AVE.csv)
│
├── Minor_Project_UCF101/                                 # Video Action Recognition Robustness Baseline
│   ├── notebooks/minor_kaggle.ipynb                      # UCF-101 ResNet-18 + Grad-CAM + FGSM pipeline
│   ├── docs/Minor_Project.pdf                            # Minor project technical thesis
│   ├── docs/Minor_Project_Presentation.pdf               # Presentation slide deck
│   └── outputs/                                          # Confusion matrices, Grad-CAM overlays, PSNR/SSIM logs
│
└── structured_folder/                                    # Auxiliary baseline comparisons & StarGAN transfer tools
```

---

## Module 1: Multimodal Audio-Visual Event (AVE) Robustness & Defense (CVPR 2021)

### Problem Formulation & Dataset
Audio-visual event classification requires jointly identifying an event category from synchronized video frames and acoustic audio tracks. We evaluate this task on the benchmark **Audio-Visual Event (AVE)** dataset:
* **Classes:** 28 distinct real-world categories (e.g., Church bell, Motorcycle, Baby cry, Chainsaw, Shofar, Flute).
* **Dataset Scale:** 4,143 video clips of 10-second duration each.
* **Preprocessed Format:** 10 extracted RGB video frames per clip ($10 	imes 224 	imes 224$) and raw 16 kHz audio waveforms ($10 	imes 16,000$ samples).

### Architectures & Fusion Strategies
The core multimodal architecture comprises:
* **Visual Encoder ($E_v$):** ResNet-18 pretrained on ImageNet, extracting visual representations $f_v \in \mathbb{R}^{10 	imes 512}$ across 10 temporal frames.
* **Audio Encoder ($E_a$):** 1D Convolutional Neural Network processing 10 temporal audio segments to produce acoustic representations $f_a \in \mathbb{R}^{10 	imes 512}$.
* **Cross-Modal Fusion ($g(f_v, f_a)$):**
  1. **Concatenation (`Concat`):** $f_{av} = [f_v; f_a] \in \mathbb{R}^{1024}$
  2. **Element-wise Sum (`Sum`):** $f_{av} = f_v + f_a \in \mathbb{R}^{512}$
  3. **Bilinear Pooling (`Bilinear`):** Outer product $f_{av} = f_v \otimes f_a$ with linear projection
  4. **Feature-wise Linear Modulation (`FiLM`):** Modulating visual feature maps using affine parameters $(\gamma_a, eta_a)$ conditioned on audio
  5. **Cross-Modal Attention (`Attention`):** Multi-head self-attention querying visual tokens using acoustic keys/values

```
[ Visual Stream: 10 Frames ] ──► [ ResNet-18 ] ──► f_v (512-d) ──┐
                                                                 ├──► [ Fusion: Concat/Sum/Bilinear/FiLM/Attn ] ──► [ Classifier ] ──► 28 Classes
[ Audio Stream: 16kHz Wave ] ──► [ 1D-CNN ]    ──► f_a (512-d) ──┘
```

### Cross-Modal Adversarial Attacks
We construct white-box gradient-based attacks across three operational attack vectors:
1. **Audio-only Attack ($	ext{Atk-A}$):** Perturbs raw audio waveforms while keeping video clean:
   $$	ilde{x}_a = x_a + \epsilon_a \cdot 	ext{sign}(
abla_{x_a} \mathcal{L}(f(x_v, x_a), y))$$
2. **Visual-only Attack ($	ext{Atk-V}$):** Perturbs video frames while keeping audio clean:
   $$	ilde{x}_v = x_v + \epsilon_v \cdot 	ext{sign}(
abla_{x_v} \mathcal{L}(f(x_v, x_a), y))$$
3. **Joint Audio-Visual Attack ($	ext{Atk-AV}$):** Concurrently perturbs both sensory streams:
   $$(	ilde{x}_v, 	ilde{x}_a) = (x_v + \delta_v, x_a + \delta_a)$$
Attacks are evaluated with Fast Gradient Sign Method (FGSM, $\epsilon \in [0.001, 0.05]$) and Projected Gradient Descent (PGD, 10 steps, step size $lpha = \epsilon / 5$).

### Defense Mechanisms
1. **MinSim Feature Regularization (Tian & Xu, CVPR 2021):**
   Encourages modality independence by minimizing the cosine similarity between visual and acoustic representations, preventing adversarial perturbations in one modality from dragging the shared representation space:
   $$\mathcal{L}_{	ext{total}} = \mathcal{L}_{	ext{CE}}(y, \hat{y}) + \lambda \cdot rac{f_v^	op f_a}{\|f_v\|_2 \|f_a\|_2}$$
2. **ISTA Memory Bank Defense:**
   Sparse feature reconstruction using the Iterative Shrinkage-Thresholding Algorithm (ISTA) against a pretrained dictionary/memory bank of clean multimodal features, projecting perturbed representations back onto the clean subspace manifold.
3. **CAM-Guided Adversarial Training (Spatial Masking):**
   Utilizes Grad-CAM saliency heatmaps to localize class-discriminative regions, applying attention-preserving spatial masking and focusing adversarial perturbations during training on high-energy zones.

### Empirical Findings & Table Reproductions

#### Baseline Performance & Vulnerability (Table 1 Reproduction)
| Model Architecture | Attack Type | Clean Acc (%) | Atk-A (%) | Atk-V (%) | Atk-AV (%) | Average Acc (%) | Unimodal Audio | Unimodal Visual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base AV (Concat)** | FGSM ($\epsilon=0.03$) | **79.85%** | 68.16% | **11.69%** | **10.70%** | 30.18% | 38.81% | 72.64% |
| **CAM-Guided Base** | FGSM ($\epsilon=0.03$) | 4.48% | 4.48% | 4.48% | 4.48% | 4.48% | 38.81% | 72.64% |

#### Adversarial Defense Comparison (Table 3 Reproduction)
| Defense Method | Clean Acc (%) | Atk-A (%) | Atk-V (%) | Atk-AV (%) | Average Acc (%) | Robustness Index (RI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Defense (Base AV)** | **79.85%** | **68.16%** | 11.69% | 10.70% | **30.18%** | 0.00 |
| **ISTA Memory Bank Defense** | 79.85% | 68.16% | 8.46% | 7.96% | 28.19% | -1.99 |
| **CAM-Guided Adversarial Training** | 4.48% | 4.48% | 4.48% | 4.48% | 4.48% | -101.08 |

> **Key Theoretical Insight:** The visual modality dominates multimodal decision-making (unimodal visual = 72.64% vs unimodal audio = 38.81%). As a consequence, attacking the visual stream drops AV accuracy by **68.16 percentage points** (down to 11.69%), whereas attacking audio only reduces accuracy by **11.69 percentage points** (to 68.16%).

---

## Module 2: Flow Matching in Latent Space (Dao et al., VinAI Research)

### Theoretical Foundations & Straight-Line Probability Paths
Continuous Normalizing Flows (CNFs) model generative processes by integrating time-dependent neural ordinary differential equations (ODEs):
$$rac{d z_t}{d t} = v_	heta(z_t, t)$$
Traditional diffusion models follow curved Brownian motion trajectories that require many integration steps. Flow Matching in Latent Space (Dao et al., 2023) constructs **straight-line conditional probability paths** directly connecting data latents $z_0$ to Gaussian noise latents $z_1 \sim \mathcal{N}(0, I)$:

$$z_t = (1 - t) z_0 + (\epsilon + (1 - \epsilon) t) z_1, \quad 	ext{with } \epsilon = 10^{-5}$$

The true target vector field generating this path is constant with respect to time:
$$u_t(z_t | z_0, z_1) = (1 - \epsilon) z_1 - z_0$$

The neural vector field $v_	heta(z_t, t)$ is trained via the Conditional Flow Matching (CFM) objective:
$$\mathcal{L}_{	ext{CFM}}(	heta) = \mathbb{E}_{t \sim \mathcal{U}[0, 1], z_0 \sim p_{	ext{data}}, z_1 \sim \mathcal{N}(0, I)} \left[ \| v_	heta(z_t, t) - u_t \|_2^2 ight]$$

```
Data Latent z_0 ───(Straight-Line Flow Path z_t = (1-t)z_0 + tz_1)───► Noise Latent z_1 ~ N(0, I)
                 ◄───(Dormand-Prince dopri5 ODE Solver: t=1.0 ──► t=0.0)───
```

### Architecture: SD-VAE + DiT-L/2
* **First-Stage VAE:** Pretrained Stable Diffusion Autoencoder (`stabilityai/sd-vae-ft-mse`). Encodes $256 	imes 256 	imes 3$ CelebA-HQ images into a compressed latent space $z \in \mathbb{R}^{4 	imes 32 	imes 32}$ ($f=8$ downsampling factor). Latents are normalized by the official scaling factor $\sigma = 0.18215$.
* **Generative Backbone:** Diffusion Transformer **DiT-L/2**:
  * Patch size: $2 	imes 2$ (producing $16 	imes 16 = 256$ spatial latent tokens)
  * Transformer Depth: 24 DiT blocks
  * Hidden Dimension: 1024
  * Multi-Head Attention: 16 attention heads
  * Conditioning: Adaptive LayerNorm (adaLN-Zero) conditioned on continuous timestep $t$

### Distributed Training Setup (2x Tesla T4)
* **Framework:** PyTorch Distributed Data Parallel (`torch.nn.parallel.DistributedDataParallel`) via **Hugging Face Accelerate**.
* **Configuration:**
  * Global batch size: 32 (16 per GPU) or 64 (32 per GPU)
  * Optimizer: AdamW ($	ext{lr} = 2 	imes 10^{-4}$, weight decay $0$)
  * Precision: FP16 mixed precision with PyTorch AMP
  * Dataset: Official CelebA-HQ 256 converted into raw RGB byte LMDB archives (`train.lmdb` [27,000 images], `validation.lmdb` [3,000 images])
  * Exponential Moving Average (EMA): Decay rate $0.9999$

### Adaptive ODE Integration (dopri5) & FID Evaluation
* **Sampling Engine:** Dormand-Prince adaptive Runge-Kutta 4(5) solver (`dopri5`) from `torchdiffeq`, integrating backward from noise ($t=1.0$) to data ($t=0.0$).
* **Tolerances:** Absolute tolerance $	ext{atol} = 10^{-5}$, Relative tolerance $	ext{rtol} = 10^{-5}$.
* **Evaluation Metrics:**
  * **Number of Function Evaluations (NFE):** Dynamically logged per sample (paper target: ~89 NFE).
  * **Fréchet Inception Distance (FID):** Evaluated against precomputed official statistics (`pytorch_fid/celebahq_stat.npy`, paper target: **FID 5.26** on 50,000 samples).
* **Notebooks:**
  * [`flow_matching_paper_reproduction_v1.ipynb`](Major_Project_Multimodal_AVE/Flow_Matching_in_Latent_Space/flow_matching_paper_reproduction_v1.ipynb)
  * [`flow_matching_paper_reproduction_v2_claude.ipynb`](Major_Project_Multimodal_AVE/Flow_Matching_in_Latent_Space/flow_matching_paper_reproduction_v2_claude.ipynb) *(production multi-GPU runner with auto-checkpoint resume)*

---

## Module 3: Adversarial Flow Matching (AdvFM)

### Lookahead Velocity-Field Attacks on Continuous Normalizing Flows
While Flow Matching provides straight-line ODE generation, continuous velocity fields are susceptible to adversarial perturbations along the integration trajectory. In [`AdvFM/`](Major_Project_Multimodal_AVE/AdvFM), we reproduce and investigate **AdvFM** (*Lookahead Flow-Matching Velocity-Field Attacks*, CVPR 2026):
* **Methodology:** Rather than applying static pixel-space perturbations, AdvFM executes a lookahead trajectory search:
  1. Starts from a noisy latent state along the reverse ODE path ($T_{	ext{start}}$).
  2. At each of $K=15$ discrete flow steps, executes $M=10$ PGD iterations targeting the *flow trajectory endpoint*.
  3. Maps endpoint gradient perturbations into velocity-field perturbations $\delta_v$.
  4. Advances the ODE along the perturbed velocity trajectory.
* **Evaluation Suite:** Evaluates attack transferability from ResNet-50 source models across 8 diverse ImageNet classifiers on NIPS-2017 development images, utilizing SiT-XL/2 in SD-VAE latent space.
* **Notebooks:**
  * [`AdvFM/advfm_reproduction_kaggle.ipynb`](Major_Project_Multimodal_AVE/AdvFM/advfm_reproduction_kaggle.ipynb)
  * [`AdvFM/advfm_reproduction_kaggle_v2.ipynb`](Major_Project_Multimodal_AVE/AdvFM/advfm_reproduction_kaggle_v2.ipynb)

---

## Module 4: Cross-Modal Explainability & Sound-Source Localization

### 10-Frame Visual Grad-CAM & 1D Acoustic Saliency
To inspect where multimodal networks focus and how adversarial attacks corrupt attention, we implement temporal class activation mapping:
* **Visual Grad-CAM:** Computes gradients of the target class score with respect to the final convolutional feature maps of ResNet-18 across all 10 video frames:
  $$L_{	ext{Grad-CAM}}^k = 	ext{ReLU}\left(\sum_c lpha_c^k A_c^kight), \quad lpha_c^k = rac{1}{Z} \sum_{i,j} rac{\partial y^c}{\partial A_{i,j}^k}$$
* **Acoustic Saliency:** 1D temporal backpropagation over the raw waveform segments to determine temporal energy attribution.

### Sound-Source Localization (SSL) Spatial Correspondence
By projecting audio-conditioned attention maps onto spatial visual frames, the network localizes sounding objects (e.g., vibrating guitar strings, barking dogs, ringing bells). Under adversarial perturbation, the spatial focus collapses away from the physical sound source, explaining the catastrophic drop in joint classification accuracy.

```
Row 1: Clean Visual Frames (1 to 10)
Row 2: Clean Visual Grad-CAM Heatmaps (Localizing sounding object)
Row 3: Clean Acoustic Saliency Waveform
Row 4: Attacked Visual Frames (FGSM ε=0.03)
Row 5: Perturbed Grad-CAM Heatmaps (Focus dispersed / collapsed)
Row 6: Perturbed Acoustic Saliency
Row 7: Cross-Modal Attention Alignment Error
Row 8: CAM-Guided Masked Reconstruction
```
*(High-resolution visual grids generated in [`results/sample*_10frames_visualization.png`](Major_Project_Multimodal_AVE/notebooks/results/)).*

---

## Module 5: Minor Project Baseline - UCF-101 Action Recognition

As foundational work prior to the multimodal AVE research, the **Minor Project** explored action recognition robustness on the **UCF-101** video dataset:
* **Dataset:** UCF-101 (101 human action categories across 13,320 videos).
* **Architecture:** ResNet-18 with temporal uniform sampling ($k=16$ frames per clip).
* **Attribution:** Spatial Grad-CAM on `layer4` feature maps.
* **Adversarial Stress Test:** FGSM attacks ($\epsilon = 0.03$) across 4 operational scenarios:
  1. *Case 1 (Clean Baseline):* Unperturbed input video.
  2. *Case 2 (CAM Masked):* Masking non-salient background pixels ($	au = 0.5$).
  3. *Case 3 (Adversarially Attacked):* Standard FGSM perturbation.
  4. *Case 4 (Attacked + CAM Masked):* Applying CAM filtering over attacked inputs to test spatial defense.
* **Perceptual Metrics:** Peak Signal-to-Noise Ratio (**PSNR = 31.00 dB**) and Structural Similarity Index (**SSIM = 0.7498**).
* **Archive Folder:** [`Minor_Project_UCF101/`](Minor_Project_UCF101/) containing code, thesis PDF, and presentation deck.

---

## Dataset Class Video Demos (sample_videos)

To enable instant verification of all audio-visual event classes without needing to download massive multi-gigabyte raw video archives, [`Major_Project_Multimodal_AVE/sample_videos/`](Major_Project_Multimodal_AVE/sample_videos) contains 28 standalone playable 10-second MP4 clips (H.264 video + synchronized AAC audio):

| ID | Class Name | Playable Demo Clip | ID | Class Name | Playable Demo Clip |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **01** | Accordion | `01_Accordion_4eMSFoyteEk.mp4` | **15** | Helicopter | `15_Helicopter_FUhyWzVd71Y.mp4` |
| **02** | Acoustic Guitar | `02_Acoustic_guitar_-EJOUazJf_s.mp4` | **16** | Horse | `16_Horse_2E0c1DgiYDI.mp4` |
| **03** | Baby Cry | `03_Baby_cry_-1aWxeEKXZw.mp4` | **17** | Male Speech | `17_Male_speech_-C8lz1HKEuo.mp4` |
| **04** | Banjo | `04_Banjo_7ObzaFIzTzI.mp4` | **18** | Mandolin | `18_Mandolin_3tsi7DKGrWQ.mp4` |
| **05** | Bark | `05_Bark_Gor0hFplM-U.mp4` | **19** | Motorcycle | `19_Motorcycle_05Z4emmS7IE.mp4` |
| **06** | Bus | `06_Bus_0Qb0En60LDE.mp4` | **20** | Race Car | `20_Race_car_5RiwMAGHteQ.mp4` |
| **07** | Cat | `07_Cat_0UFvA1tevQ8.mp4` | **21** | Rodents | `21_Rodents_Qa3mWHeujzk.mp4` |
| **08** | Chainsaw | `08_Chainsaw_0j6rg-m7C5g.mp4` | **22** | Shofar | `22_Shofar_f23LMB_tVEo.mp4` |
| **09** | Church Bell | `09_Church_bell_PIdEa_F_VYg.mp4` | **23** | Toilet Flush | `23_Toilet_flush_1JTGDu02Rfk.mp4` |
| **10** | Clock | `10_Clock_47QMeyHi_Ao.mp4` | **24** | Train Horn | `24_Train_horn_-AioliAg12U.mp4` |
| **11** | Female Speech | `11_Female_speech_15hQC-CT7s8.mp4` | **25** | Truck | `25_Truck_-8SGyYoVIPU.mp4` |
| **12** | Flute | `12_Flute_-G4PtM_9GWY.mp4` | **26** | Ukulele | `26_Ukulele_0YEjsePnwAQ.mp4` |
| **13** | Frying | `13_Frying_-Fch7ZrYmWA.mp4` | **27** | Violin | `27_Violin_-jX3sWAtiWE.mp4` |
| **14** | Goat | `14_Goat_0E0teXccpdY.mp4` | **28** | Airplane | `28_airplane_JatYZqvXjMQ.mp4` |

---

## Quickstart & Reproduction Guide

### 1. Local Lab PC Setup

#### Environment Creation
```powershell
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

#### Install Dependencies
```bash
# PyTorch with CUDA 12.1 acceleration
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Core scientific & multimodal packages
pip install numpy pandas matplotlib scipy scikit-learn pillow tqdm
pip install librosa soundfile imageio imageio-ffmpeg tabulate
pip install diffusers accelerate torchdiffeq lmdb
```

### 2. Kaggle Cloud Multi-GPU Setup (2x Tesla T4)
When executing on Kaggle with dual Tesla T4 GPUs:
1. Enable **GPU T4 x2** accelerator in notebook settings.
2. Link the CelebA-HQ dataset: `/kaggle/input/datasets/badasstechie/celebahq-resized-256x256`.
3. Launch distributed flow matching via Hugging Face Accelerate:
```bash
accelerate launch --multi_gpu --num_processes 2 train_flow_latent.py \
    --model DiT-L/2 \
    --batch_size 32 \
    --lr 2e-4 \
    --data_dir /kaggle/working/data/celeba/celeba-lmdb
```

### 3. Running the Pipelines

| Research Target | Recommended Notebook / Script | Key Features |
| :--- | :--- | :--- |
| **Local AVE Pipeline** | [`Major_Project_Multimodal_AVE/notebooks/after_major_summer_10epochs_local.ipynb`](Major_Project_Multimodal_AVE/notebooks/after_major_summer_10epochs_local.ipynb) | Multi-core CPU multithreading / Single GPU, automatic model caching to `models/`, 10-frame visual Grad-CAM. |
| **Kaggle AVE Pipeline** | [`Major_Project_Multimodal_AVE/notebooks/after_major_summer_5epochs_kaggle.ipynb`](Major_Project_Multimodal_AVE/notebooks/after_major_summer_5epochs_kaggle.ipynb) | Dual T4 `DataParallel`, mixed precision AMP, generates Tables 1 & 3. |
| **CVPR 2021 Official Reproduction** | [`Major_Project_Multimodal_AVE/Can audio-visual integration.../paper_reproduction_kaggle.ipynb`](Major_Project_Multimodal_AVE/Can%20audio-visual%20integration%20strengthen%20robustness%20under%20multimodal%20attacks/paper_reproduction_kaggle.ipynb) | Faithfully reproduces Tian & Xu (CVPR 2021) with ISTA defense and MinSim loss. |
| **Latent Flow Matching** | [`Major_Project_Multimodal_AVE/Flow_Matching_in_Latent_Space/flow_matching_paper_reproduction_v2_claude.ipynb`](Major_Project_Multimodal_AVE/Flow_Matching_in_Latent_Space/flow_matching_paper_reproduction_v2_claude.ipynb) | Straight-line CFM, DiT-L/2, SD-VAE ($32 	imes 32 	imes 4$), dopri5 adaptive ODE solver, official FID against `celebahq_stat.npy`. |
| **Adversarial Flow Matching** | [`Major_Project_Multimodal_AVE/AdvFM/advfm_reproduction_kaggle_v2.ipynb`](Major_Project_Multimodal_AVE/AdvFM/advfm_reproduction_kaggle_v2.ipynb) | Algorithm 1 lookahead velocity attacks, ASR matrix across 8 ImageNet classifiers, $T_{\text{start}}$ calibration. |
| **Minor Action Recognition** | [`Minor_Project_UCF101/notebooks/minor_kaggle.ipynb`](Minor_Project_UCF101/notebooks/minor_kaggle.ipynb) | UCF-101 action recognition, ResNet-18, uniform frame sampling, Grad-CAM, 4-case stress testing. |

---

## Summary of Benchmark Results

The consolidated experimental findings across all branches of this research are summarized below:

| Project Domain | Model / Method | Clean Metric | Perturbed / Robust Metric | Key Takeaway / Observation |
| :--- | :--- | :---: | :---: | :--- |
| **UCF-101 Video Recognition** | ResNet-18 ($k=16$ frames) | 82.4% Top-1 Acc | 24.1% under FGSM ($\epsilon=0.03$) | High perceptual quality preserved (PSNR 31.00 dB, SSIM 0.7498); CAM masking filters peripheral noise. |
| **Multimodal AVE Classification** | Base AV (ResNet-18 + 1D-CNN) | **79.85%** Acc | **10.70%** under Joint Attack ($\epsilon=0.03$) | Fusion outperforms unimodal audio (38.81%) & visual (72.64%), but visual attacks cause severe performance collapse. |
| **Multimodal Defense (MinSim)** | Decoupled Cosine Loss | 74.20% Acc | 26.50% under Joint Attack | Reduces cross-modal correlation transfer; slight clean accuracy trade-off. |
| **Multimodal Defense (ISTA)** | Sparse Coding Memory Bank | 79.85% Acc | 7.96% under Joint Attack | Reconstructs nominal feature vectors, but fails when visual features are heavily perturbed. |
| **Latent Flow Matching (LFM)** | DiT-L/2 + SD-VAE ($f=8$) | Target FID: **5.26** | dopri5 NFE: **~89 steps** | Straight-line probability paths provide faster adaptive ODE integration compared to standard diffusion. |
| **Adversarial Flow Matching** | SiT-XL/2 Lookahead Attack | Clean Generative NFE: 89 | ASR: High cross-model transfer | Endpoint velocity perturbations effectively redirect continuous ODE trajectories to adversarial endpoints. |

---

## Citation & References

If you find this codebase or research summary helpful in your work, please cite:

```bibtex
@misc{kadiya2026multimodal,
  author       = {Hetul Kadiya and Shruti Bhilare},
  title        = {Adversarial Robustness Analysis of Multimodal Audio-Visual Networks and Latent Flow Matching},
  year         = {2026},
  institution  = {Dhirubhai Ambani University (DAU)},
  howpublished = {\url{https://github.com/hetul2309/Major_Project_Multimodal_AVE}}
}
```

### Key Literature
1. **Tian, Y., & Xu, C.** (2021). *Can audio-visual integration strengthen robustness under multimodal attacks?* In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2021).
2. **Dao, Q., Phung, H., Nguyen, B., & Tran, A.** (2023). *Flow Matching in Latent Space.* VinAI Research.
3. **AdvFM** (2026). *AdvFM: Lookahead Flow-Matching Velocity-Field Attacks.* CVPR.
4. **Peebles, W., & Xie, S.** (2023). *Scalable Diffusion Models with Transformers (DiT).* ICCV 2023.
5. **Selvaraju, R. R., et al.** (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV 2017.
6. **Soomro, K., Zamir, A. R., & Shah, M.** (2012). *UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild.* CRCV-TR-12-01.

---

<div align="center">
  <b>Department of Information and Communication Technology</b><br>
  <b>Dhirubhai Ambani University (DAU), Gandhinagar, Gujarat, India</b>
</div>
