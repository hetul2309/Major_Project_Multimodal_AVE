# Audio-Visual & Multimodal Robustness Research Project

This repository contains the complete research codebase, architectures, and evaluation notebooks for multimodal robustness analysis under adversarial attacks across Audio-Visual Event (**AVE**) classification and video action recognition (**UCF-101**).

---

## 📁 Repository Structure

`	ext
Major_Project/
├── Major_Project_Multimodal_AVE/      # Primary Research: Multimodal AVE Robustness
│   ├── notebooks/
│   │   ├── after_summer_10frames_5epochs.ipynb   # Main execution notebook (GPU/CPU adaptive)
│   │   ├── CAM_implementation.ipynb              # Cross-modal Grad-CAM visualizations
│   │   └── ...
│   ├── src/                                      # Modular source code (models, attacks, training)
│   ├── data/                                     # CSV annotations & dataset loader scripts
│   │   ├── train_AVE.csv                         # Training split metadata
│   │   └── val_AVE.csv                           # Validation split metadata
│   └── docs/                                     # Architectural docs and figures
│
├── Minor_Project_UCF101/              # UCF-101 action recognition models & notebooks
├── structured_folder/                 # Baseline comparison pipelines & scripts
├── .gitignore                         # Excludes large media datasets (>100MB safeguards)
└── README.md                          # Quickstart and execution guide
`

---

## 🚀 Lab PC Setup & Quickstart Guide

Follow these steps when setting up this project on your lab computer.

### 1. Clone the Private Repository
`ash
git clone https://github.com/hetul2309/<YOUR-REPO-NAME>.git
cd Major_Project
`

### 2. Set Up Python Environment
Create and activate an isolated Python virtual environment:

**Windows (PowerShell):**
`powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
`

**Linux / macOS:**
`ash
python3 -m venv .venv
source .venv/bin/activate
`

### 3. Install Dependencies

**If the lab PC has an NVIDIA GPU (CUDA):**
`ash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas matplotlib librosa pillow tqdm tabulate
`

**If the lab PC is CPU-only:**
`ash
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib librosa pillow tqdm tabulate
`

---

## 📊 Dataset Placement (AVE Dataset)

Due to GitHub size limits, dataset frames and audio clips are not tracked in Git. Download the AVE dataset from Kaggle or your cloud storage and place it in:

`	ext
Major_Project/Major_Project_Multimodal_AVE/data/
├── train_AVE.csv
├── val_AVE.csv
├── audio/          # Unzipped audio WAV files
└── frames/         # Unzipped extracted video frames (000001.jpg, ...)
`

*Note:* fter_summer_10frames_5epochs.ipynb will automatically detect the dataset in ./data or /kaggle/input.

---

## 💻 Running with Antigravity / Jupyter

### In Antigravity IDE / VS Code
1. Open the folder in Antigravity:
   `ash
   agy open .
   `
   *(or open folder Major_Project from the Antigravity menu).*
2. Select your Python interpreter: .venv\Scripts\python.exe.
3. Open Major_Project_Multimodal_AVE/notebooks/after_summer_10frames_5epochs.ipynb.

### Execution Modes
The main notebook is **device-adaptive**:
* **On GPU**: Automatically enables mixed-precision AMP (utocast) and multi-GPU 
n.DataParallel if more than 1 GPU is detected.
* **On CPU**: Automatically degrades gracefully without errors (safe utocast, GradScaler bypass, and memory management).
* **Batch Size**: Default is atch_size = 4. If testing on low-RAM systems, set atch_size = 2 in Config.

---

## 🛠️ Key Pipeline Phases in fter_summer_10frames_5epochs.ipynb

| Phase | Description |
|---|---|
| **Phase 1** | Baseline training for AV Multimodal, Unimodal-Audio, and Unimodal-Visual models |
| **Phase 2 & 3** | Adversarial attacks (FGSM) + 10-frame visual Grad-CAM & 1D audio Temporal-CAM |
| **Phase 4** | Saliency stability sweep across perturbation magnitudes ($\epsilon$) |
| **Phase 5** | Cross-modal Sound-Source Localization heatmaps |
| **Phase 6 & 6.5** | CAM-guided spatial masking & 8-row temporal visualization grids across 3 distinct classes |
| **Phase 7** | CAM-Guided Adversarial Training (1-pass gradient saliency) |
| **Phase 8 & 9** | Comprehensive robustness evaluation (Tables 1 & 3) saved directly to CSV and archived |
