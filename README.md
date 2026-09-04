# Audio-Visual & Multimodal Robustness Research Project

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat&logo=python)](https://www.python.org)
[![License](https://img.shields.io/badge/License-Academic-blue.svg)](#)

This repository contains the complete research codebase, neural architectures, adversarial attack pipelines, and evaluation notebooks for **Multimodal Robustness Analysis under Cross-Modal Adversarial Attacks** across Audio-Visual Event (**AVE**) classification and video action recognition (**UCF-101**).

---

## 📁 Repository Structure

```text
Major_Project_Multimodal_AVE/
├── Major_Project_Multimodal_AVE/            # Primary Research: Multimodal AVE Robustness
│   ├── notebooks/
│   │   ├── after_major_summer_10epochs_local.ipynb  # Primary Local Pipeline (10 Epochs, Model Caching, CAM Fixes)
│   │   ├── after_major_summer_5epochs_kaggle.ipynb # Kaggle Cloud Pipeline (5 Epochs)
│   │   ├── CAM_implementation.ipynb                # Cross-modal Grad-CAM visualizations
│   │   └── results/                                # Generated comparison charts, tables, & CAM grids
│   │       ├── table1.csv                          # Model baseline performance metrics
│   │       ├── table3.csv                          # Adversarial robustness under FGSM/PGD
│   │       └── sample*_10frames_visualization.png  # 8-row x 10-frame temporal saliency figures
│   ├── sample_videos/                              # 🎬 28 playable MP4 video samples (1 per dataset class with audio)
│   ├── models/                                     # Saved checkpoint directory (.pth weights cached across runs)
│   ├── src/                                        # Modular source code (models, attacks, dataset loaders)
│   ├── data/                                       # CSV annotation lists (train_AVE.csv, val_AVE.csv)
│   └── docs/                                       # Architecture diagrams and documentation
│
├── Minor_Project_UCF101/                    # Action recognition robustness on UCF-101
├── structured_folder/                       # Baseline comparison architectures & utility scripts
├── .gitignore                               # Safeguards excluding large binary datasets (>100MB)
└── README.md                                # Project documentation and execution guide
```

---

## 🎬 Dataset Class Video Demos (`sample_videos/`)

To facilitate quick visual inspection without loading heavy dataset archives, the [`Major_Project_Multimodal_AVE/sample_videos/`](Major_Project_Multimodal_AVE/sample_videos) folder contains standalone 10-second MP4 video clips (H.264 video + synchronized AAC audio) representing each of the **28 AVE categories**:

| ID | Category | Video File | ID | Category | Video File |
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

## 🚀 Lab PC Setup & Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/hetul2309/Major_Project_Multimodal_AVE.git
cd Major_Project_Multimodal_AVE
```

### 2. Set Up Virtual Environment
Create and activate an isolated Python environment:

**Windows (PowerShell):**
```powershell
python -m venv major_env
.\major_env\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv major_env
source major_env/bin/activate
```

### 3. Install Dependencies

**GPU / CUDA Environment:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas matplotlib librosa pillow tqdm soundfile imageio imageio-ffmpeg tabulate
```

**CPU-Only Environment:**
```bash
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib librosa pillow tqdm soundfile imageio imageio-ffmpeg tabulate
```

---

## 📊 Dataset Placement (AVE Dataset)

Due to GitHub repository limits, raw dataset media (frames and audio clips) are excluded via `.gitignore`. 

Extract the preprocessed dataset into either of the following supported directory structures:

```text
Major_Project_Multimodal_AVE/Major_Project_Multimodal_AVE/ave_preprocessed_dataset/
├── train_AVE.csv
├── val_AVE.csv
├── audio/          # Category subdirectories containing WAV audio files
└── frames/         # Category subdirectories containing extracted frame sequences (.jpg)
```
*(The local notebook automatically scans parent and subfolder paths for `train_AVE.csv` and `val_AVE.csv`).*

---

## 💻 Running the Research Notebooks

### 1. Local 10-Epoch Pipeline
Open [`Major_Project_Multimodal_AVE/notebooks/after_major_summer_10epochs_local.ipynb`](Major_Project_Multimodal_AVE/notebooks/after_major_summer_10epochs_local.ipynb) in **Antigravity IDE** or **VS Code / Jupyter**.

**Key Features:**
* **Automatic Model Caching**: Saves trained weights to `Major_Project_Multimodal_AVE/models/` (`model_av_10epochs.pth`, `model_audio_10epochs.pth`, `model_visual_10epochs.pth`, `model_cam_adv_10epochs.pth`). If model checkpoints exist, retraining is bypassed automatically.
* **10-Frame Multi-Sample Visualizations**: Produces detailed 8-row temporal Grad-CAM and cross-modal perturbation comparisons.
* **Auto Device-Adaptive**: Seamlessly utilizes CUDA GPUs with Automatic Mixed Precision (AMP) or falls back to multi-core CPU execution.

---

## 🔬 Pipeline Architecture & Execution Phases

| Phase | Module | Description |
| :---: | :--- | :--- |
| **Phase 1** | Baseline Training | Joint Audio-Visual (ResNet-18 + 1D Conv), Unimodal Visual, and Unimodal Audio models |
| **Phase 2 & 3** | Adversarial Attacks & CAM | FGSM attacks across modalities + 10-frame visual Grad-CAM and 1D temporal Audio Saliency |
| **Phase 4** | Perturbation Sweep | Saliency stability and degradation across perturbation magnitudes ($\epsilon \in [0.001, 0.05]$) |
| **Phase 5** | Sound-Source Localization | Cross-modal heatmaps matching audio activity with visual event regions |
| **Phase 6 & 6.5** | Multi-Sample Visualizations | 8-row temporal grids comparing clean, attacked, CAM-guided, and masked frames |
| **Phase 7** | CAM Adversarial Defense | CAM-Guided Adversarial Training with attention-preserving spatial masking |
| **Phase 8 & 9** | Robustness Evaluation | Generation of Tables 1 & 3, saving CSVs and visual plots directly to `results/` |

---

## 👨‍💻 Authors & Research Info

* **Hetul Kadiya** ([@hetul2309](https://github.com/hetul2309))
* Multimodal Audio-Visual Robustness & Adversarial Defense Project
