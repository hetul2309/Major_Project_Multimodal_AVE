# --- CELL 0 (markdown) ---
# Audio-Visual Event Robustness: Multimodal Attacks and Sparse Coding Defense
This notebook implements the methodology of the CVPR 2021 paper: 
**"Can audio-visual integration strengthen robustness under multimodal attacks?"**

We implement the pipeline in **4 Phases**:
1. **Phase 1: Setup, Configuration, and Dataset Loader** (with synthetic data fallback)
2. **Phase 2: Model Architecture and Standard Training**
3. **Phase 3: Multimodal Adversarial Attacks (FGSM, PGD, MIM)**
4. **Phase 4: Dictionary Learning and ISTA-Based Sparse Coding Defense**

# --- CELL 1 (markdown) ---
### Setup & Imports

# --- CELL 2 (code) ---
import os
import csv
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from PIL import Image

# Try to import librosa for audio loading
try:
    import librosa
except ImportError:
    print("Warning: librosa is not installed. Real dataset audio loading will not work.")

# Set reproducibility seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
print("Setup complete. PyTorch version:", torch.__version__)
print("GPU Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device Name:", torch.cuda.get_device_name(0))

# --- CELL 3 (markdown) ---
### Configuration
Here we define all hyperparameters, categories, and paths. You can modify these paths to point to your local AVE dataset folders.

# --- CELL 4 (code) ---
class Config:
    # Model parameters
    arch_frame = 'resnet18'
    arch_sound = 'anet'
    arch_classifier = 'concat'
    img_pool = 'maxpool'
    cls_num = 28  # 28 event classes in AVE dataset
    
    # 28 Event Categories from the AVE dataset
    categories = [
        "Church_bell", "Male_speech", "Bark", "airplane", "Race_car", "Female_speech", 
        "Helicopter", "Violin", "Flute", "Ukulele", "Frying", "Truck", "Shofar", 
        "Motorcycle", "Chainsaw", "Acoustic_guitar", "Train_horn", "Clock", "Banjo", 
        "Goat", "Baby_cry", "Bus", "Cat", "Horse", "Toilet_flush", "Rodents", 
        "Accordion", "Mandolin"
    ]
    
    # Dataset paths (update these if running locally)
    audio_path = "./data/audio"
    frame_path = "./data/frames"
    list_train = "./data/train_AVE.csv"
    list_val = "./data/val_AVE.csv"
    
    # Preprocessing settings
    num_frames = 1        # Number of frames processed per video clip (1 in paper)
    stride_frames = 8
    frameRate = 8
    imgSize = 224
    audLen = 65535        # ~6 seconds of raw audio at 11025Hz
    audRate = 11025
    
    # Training hyperparameters
    batch_size = 8
    num_epoch = 5         # Full training epochs
    lr_frame = 1e-4
    lr_sound = 1e-3
    lr_classifier = 1e-3
    beta1 = 0.9
    weight_decay = 1e-4
    
    # Run parameters
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = 0

config = Config()
print("Config instantiated. Using device:", config.device)

# --- CELL 5 (markdown) ---
## Phase 1: Setup, Configuration, and Dataset Loader

### How the Paper Uses the Dataset
- **Audio**: Resampled to 11025Hz, cropped/padded to 65535 samples, and fed as a 1D raw waveform.
- **Visual**: Decoded at 8fps, resized to 224x224, normalized using ImageNet statistics, and processed as a single frame per clip.

### Fallback/Synthetic Mode
To make the notebook run immediately without loading external datasets, `AVDataset` automatically switches to **Synthetic Mode** if CSV files/directories do not exist. It will generate random tensors of identical shape so you can verify the pipeline.

# --- CELL 6 (code) ---
class AVDataset(Dataset):
    def __init__(self, list_sample_path, opt, split='train', synthetic=False):
        self.num_frames = opt.num_frames
        self.stride_frames = opt.stride_frames
        self.fps = opt.frameRate
        self.imgSize = opt.imgSize
        self.audRate = opt.audRate
        self.audLen = opt.audLen
        self.audSec = 1. * self.audLen / self.audRate
        self.split = split
        self.audio_path = opt.audio_path
        self.frame_path = opt.frame_path
        self.categories = opt.categories
        self.synthetic = synthetic
        
        # Visual transforms
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        if self.split == 'train':
            self.transform = transforms.Compose([
                transforms.Resize(int(self.imgSize * 1.1), Image.BICUBIC),
                transforms.RandomCrop(self.imgSize),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(self.imgSize, Image.BICUBIC),
                transforms.CenterCrop(self.imgSize),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
            
        # Check and load CSV samples
        self.list_sample = []
        if not self.synthetic and os.path.exists(list_sample_path):
            try:
                with open(list_sample_path, 'r') as f:
                    for row in csv.reader(f, delimiter=','):
                        if len(row) >= 2:
                            self.list_sample.append(row)
                print(f"[{split}] Loaded {len(self.list_sample)} real samples from {list_sample_path}")
            except Exception as e:
                print(f"Error reading CSV: {e}. Falling back to synthetic mode.")
                self.synthetic = True
        else:
            self.synthetic = True
            
        if self.synthetic:
            # Create dummy records
            self.list_sample = [("dummy.wav", "dummy_frames", 82) for _ in range(40)]
            print(f"[{split}] Configured synthetic loader with {len(self.list_sample)} samples")

    def __len__(self):
        return len(self.list_sample)
        
    def encode_label(self, class_name):
        id_to_idx = {name: idx for idx, name in enumerate(self.categories)}
        return torch.tensor(id_to_idx.get(class_name, 0)).long()
        
    def _load_audio(self, path, center_timestamp):
        if not os.path.exists(path):
            return torch.zeros(1, self.audLen)
        if "librosa" not in globals():
            return torch.zeros(1, self.audLen)
        try:
            audio_raw, rate = librosa.load(path, sr=None, mono=True)
            if audio_raw.shape[0] < rate * self.audSec:
                n = int(rate * self.audSec / audio_raw.shape[0]) + 1
                audio_raw = np.tile(audio_raw, n)
            if rate > self.audRate:
                audio_raw = librosa.resample(audio_raw, rate, self.audRate)
                
            len_raw = audio_raw.shape[0]
            center = int(center_timestamp * self.audRate)
            start = max(0, center - self.audLen // 2)
            end = min(len_raw, center + self.audLen // 2)
            
            audio = np.zeros(self.audLen, dtype=np.float32)
            audio[self.audLen//2-(center-start): self.audLen//2+(end-center)] = audio_raw[start:end]
            if self.split == 'train':
                audio *= (random.random() + 0.5) # Jitter volume
            audio = np.clip(audio, -1.0, 1.0)
            return torch.from_numpy(audio).unsqueeze(0)
        except Exception:
            return torch.zeros(1, self.audLen)

    def _load_frame(self, path):
        if not os.path.exists(path):
            return torch.zeros(3, self.imgSize, self.imgSize)
        try:
            img = Image.open(path).convert('RGB')
            return self.transform(img)
        except Exception:
            return torch.zeros(3, self.imgSize, self.imgSize)

    def __getitem__(self, index):
        if self.synthetic:
            # Generate random synthetic features of proper shapes
            audio = torch.randn(1, self.audLen) * 0.15
            frame = torch.randn(3, self.imgSize, self.imgSize)
            label = torch.randint(0, len(self.categories), (1,)).squeeze().long()
            return {'frame': frame, 'audio': audio, 'label': label, 'info': 'synthetic'}
            
        path_audioN, path_frameN, count_framesN = self.list_sample[index]
        cls = path_audioN.split('/')[1]
        label = self.encode_label(cls)
        
        idx_margin = max(int(self.fps * 3), (self.num_frames // 2) * self.stride_frames)
        if self.split == 'train':
            center_frameN = random.randint(idx_margin + 1, int(count_framesN) - idx_margin)
        else:
            center_frameN = int(count_framesN) // 2
            
        abs_audio_path = os.path.join(self.audio_path, path_audioN[1:])
        frame_file = '{:06d}.jpg'.format(center_frameN)
        abs_frame_path = os.path.join(self.frame_path, path_frameN[1:], frame_file)
        
        center_timeN = (center_frameN - 0.5) / self.fps
        audio = self._load_audio(abs_audio_path, center_timeN)
        frame = self._load_frame(abs_frame_path)
        
        return {
            'frame': frame, 
            'audio': audio, 
            'label': label, 
            'info': (path_audioN, center_frameN)
        }

# Auto-detect if real dataset is present, otherwise fall back to synthetic
use_synthetic = not os.path.exists(config.list_train)
train_dataset = AVDataset(config.list_train, config, split='train', synthetic=use_synthetic)
val_dataset = AVDataset(config.list_val, config, split='val', synthetic=use_synthetic)

train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.workers)
val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.workers)

print("DataLoader details:")
sample_batch = next(iter(train_loader))
print("  Batch frame shape:", sample_batch['frame'].shape)
print("  Batch audio shape:", sample_batch['audio'].shape)
print("  Batch label shape:", sample_batch['label'].shape)

# --- CELL 7 (markdown) ---
## Phase 2: Model Architecture and Standard Training

We implement the models from the paper:
1. **ANet**: A 1D convolutional neural network designed to capture raw audio patterns.
2. **Resnet**: Wrapper around standard `resnet18` with specialized spatial pooling (e.g. adaptive max pooling).
3. **Classifier_Concat**: Late-fusion head that concatenates features and outputs final classification logits.
4. **NetWrapper**: Wraps all three modules for end-to-end forward pass execution.

# --- CELL 8 (code) ---
class ANet(nn.Module):
    def __init__(self):
        super(ANet, self).__init__()
        self.features = nn.Sequential(
            # Conv block 1
            nn.Conv1d(1, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Conv block 2
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Conv block 3
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Conv block 4
            nn.Conv1d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        x = self.features(x)
        b = x.size(0)
        # Global temporal pooling to obtain 512-dim feature vector
        x = F.adaptive_max_pool1d(x, 1).view(b, 512)
        return x

class Resnet(nn.Module):
    def __init__(self, original_resnet, pool_type='maxpool'):
        super(Resnet, self).__init__()
        self.pool_type = pool_type
        # Retain all layers except classification fc
        self.features = nn.Sequential(*list(original_resnet.children())[:-1])

    def forward(self, x, pool=True):
        x = self.features(x)
        if not pool:
            return x
        if self.pool_type == 'avgpool':
            x = F.adaptive_avg_pool2d(x, 1)
        elif self.pool_type == 'maxpool':
            x = F.adaptive_max_pool2d(x, 1)
        # Obtain 512-dim visual feature vector
        x = x.view(x.size(0), x.size(1))
        return x

class Classifier_Concat(nn.Module):
    def __init__(self, cls_num):
        super(Classifier_Concat, self).__init__()
        # 1024-dim concatenated representation -> logits
        self.fc1 = nn.Linear(1024, cls_num)

    def forward(self, feat_img, feat_sound):
        feat = torch.cat((feat_img, feat_sound), dim=-1)
        g = self.fc1(feat)
        return g

class NetWrapper(nn.Module):
    def __init__(self, net_sound, net_frame, net_classifier):
        super(NetWrapper, self).__init__()
        self.net_sound = net_sound
        self.net_frame = net_frame
        self.net_classifier = net_classifier

    def forward(self, frame, audio):
        feat_frame = self.net_frame(frame)
        feat_sound = self.net_sound(audio)
        pred = self.net_classifier(feat_frame, feat_sound)
        return pred, feat_frame, feat_sound

# Instantiate architectures using a version-robust loading block
net_sound = ANet()
try:
    original_resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
except AttributeError:
    original_resnet = torchvision.models.resnet18(pretrained=True)

net_frame = Resnet(original_resnet, pool_type=config.img_pool)
net_classifier = Classifier_Concat(config.cls_num)

net_wrapper = NetWrapper(net_sound, net_frame, net_classifier).to(config.device)

# Setup Loss and Optimizer
criterion = nn.CrossEntropyLoss()
param_groups = [
    {'params': net_sound.parameters(), 'lr': config.lr_sound},
    {'params': net_frame.parameters(), 'lr': config.lr_frame},
    {'params': net_classifier.parameters(), 'lr': config.lr_classifier}
]
optimizer = torch.optim.SGD(param_groups, momentum=config.beta1, weight_decay=config.weight_decay)

# Helper functions for training/evaluation
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch in loader:
        frame = batch['frame'].to(config.device)
        audio = batch['audio'].to(config.device)
        label = batch['label'].to(config.device)
        
        optimizer.zero_grad()
        preds, _, _ = model(frame, audio)
        loss = criterion(preds, label)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(preds, 1)
        correct += (predicted == label).sum().item()
        total += label.size(0)
    return total_loss / len(loader), 100 * correct / total

def eval_model(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            frame = batch['frame'].to(config.device)
            audio = batch['audio'].to(config.device)
            label = batch['label'].to(config.device)
            
            preds, _, _ = model(frame, audio)
            loss = criterion(preds, label)
            
            total_loss += loss.item()
            _, predicted = torch.max(preds, 1)
            correct += (predicted == label).sum().item()
            total += label.size(0)
    return total_loss / len(loader), 100 * correct / total

# Run training demonstration
print("--- Starting Standard Model Training (Demonstration) ---")
for epoch in range(1, config.num_epoch + 1):
    t_loss, t_acc = train_epoch(net_wrapper, train_loader, optimizer, criterion)
    v_loss, v_acc = eval_model(net_wrapper, val_loader, criterion)
    print(f"Epoch {epoch:02d} | Train Loss: {t_loss:.4f} Train Acc: {t_acc:.2f}% | Val Loss: {v_loss:.4f} Val Acc: {v_acc:.2f}%")

# --- CELL 9 (markdown) ---
## Phase 3: Multimodal Adversarial Attacks (FGSM, PGD, MIM)

We implement the core white-box adversarial attacks on both modalities:
1. **Fast Gradient Sign Method (FGSM)**: Fast single-step gradient perturbation.
2. **Projected Gradient Descent (PGD)**: Iterative sign-gradient updates with L-infinity projection bounds.
3. **Momentum Iterative Method (MIM)**: Adds temporal gradient momentum during iterative updates.

### Modal-Specific Normalization Rules
- Visual frames are un-normalized to $[0, 1]$ before applying visual budget $\epsilon_v$, clamped, and then normalized back before inference.
- Audio raw waveforms are perturbed directly using acoustic budget $\epsilon_a$ and clamped to $[-1.0, 1.0]$.

# --- CELL 10 (code) ---
# Normalize and Un-normalize functions for visual tensors
def norm_tensor(x):
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std

def inv_norm_tensor(x):
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return x * std + mean

# 1. FGSM Attack
def fgsm_attack(model, frame, audio, label, eps_v, eps_a, attack_mode='both'):
    frame_adv = frame.clone().detach()
    audio_adv = audio.clone().detach()
    
    frame_adv.requires_grad = True
    audio_adv.requires_grad = True
    
    preds, _, _ = model(frame_adv, audio_adv)
    loss = nn.CrossEntropyLoss()(preds, label)
    model.zero_grad()
    loss.backward()
    
    if attack_mode in ['both', 'visual'] and eps_v > 0:
        frame_unnorm = inv_norm_tensor(frame.clone().detach())
        grad_sign = torch.sign(frame_adv.grad.data)
        frame_adv_unnorm = frame_unnorm + eps_v * grad_sign
        frame_adv_unnorm = torch.clamp(frame_adv_unnorm, 0.0, 1.0)
        frame_adv = norm_tensor(frame_adv_unnorm)
        
    if attack_mode in ['both', 'audio'] and eps_a > 0:
        grad_sign = torch.sign(audio_adv.grad.data)
        audio_adv = audio.clone().detach() + eps_a * grad_sign
        audio_adv = torch.clamp(audio_adv, -1.0, 1.0)
        
    return frame_adv.detach(), audio_adv.detach()

# 2. PGD Attack - uniform signature with attack_mode before steps
def pgd_attack(model, frame, audio, label, eps_v, eps_a, attack_mode='both', steps=10):
    alpha_v = eps_v / 8.0
    alpha_a = eps_a / 8.0
    
    frame_adv = frame.clone().detach()
    audio_adv = audio.clone().detach()
    
    for _ in range(steps):
        frame_adv.requires_grad = True
        audio_adv.requires_grad = True
        
        preds, _, _ = model(frame_adv, audio_adv)
        loss = nn.CrossEntropyLoss()(preds, label)
        model.zero_grad()
        loss.backward()
        
        if attack_mode in ['both', 'visual'] and eps_v > 0:
            frame_adv_unnorm = inv_norm_tensor(frame_adv.detach())
            frame_unnorm = inv_norm_tensor(frame)
            grad_sign = torch.sign(frame_adv.grad.data)
            frame_adv_unnorm = frame_adv_unnorm + alpha_v * grad_sign
            # Project back to L-inf epsilon ball
            eta = torch.clamp(frame_adv_unnorm - frame_unnorm, min=-eps_v, max=eps_v)
            frame_adv_unnorm = torch.clamp(frame_unnorm + eta, 0.0, 1.0)
            frame_adv = norm_tensor(frame_adv_unnorm).detach()
            
        if attack_mode in ['both', 'audio'] and eps_a > 0:
            grad_sign = torch.sign(audio_adv.grad.data)
            audio_adv = audio_adv.detach() + alpha_a * grad_sign
            eta = torch.clamp(audio_adv - audio, min=-eps_a, max=eps_a)
            audio_adv = torch.clamp(audio + eta, -1.0, 1.0).detach()
            
    return frame_adv, audio_adv

# 3. MIM Attack - uniform signature with attack_mode before steps
def mim_attack(model, frame, audio, label, eps_v, eps_a, attack_mode='both', steps=10):
    alpha_v = eps_v / 8.0
    alpha_a = eps_a / 8.0
    
    frame_adv = frame.clone().detach()
    audio_adv = audio.clone().detach()
    
    momentum_v = torch.zeros_like(frame)
    momentum_a = torch.zeros_like(audio)
    
    for _ in range(steps):
        frame_adv.requires_grad = True
        audio_adv.requires_grad = True
        
        preds, _, _ = model(frame_adv, audio_adv)
        loss = nn.CrossEntropyLoss()(preds, label)
        model.zero_grad()
        loss.backward()
        
        if attack_mode in ['both', 'visual'] and eps_v > 0:
            grad = frame_adv.grad.data
            grad_norm = torch.norm(grad, p=1)
            if grad_norm > 1e-8:
                grad = grad / grad_norm
            momentum_v = momentum_v * 1.0 + grad
            
            frame_adv_unnorm = inv_norm_tensor(frame_adv.detach())
            frame_unnorm = inv_norm_tensor(frame)
            frame_adv_unnorm = frame_adv_unnorm + alpha_v * torch.sign(momentum_v)
            eta = torch.clamp(frame_adv_unnorm - frame_unnorm, min=-eps_v, max=eps_v)
            frame_adv_unnorm = torch.clamp(frame_unnorm + eta, 0.0, 1.0)
            frame_adv = norm_tensor(frame_adv_unnorm).detach()
            
        if attack_mode in ['both', 'audio'] and eps_a > 0:
            grad = audio_adv.grad.data
            grad_norm = torch.norm(grad, p=1)
            if grad_norm > 1e-8:
                grad = grad / grad_norm
            momentum_a = momentum_a * 1.0 + grad
            
            audio_adv = audio_adv.detach() + alpha_a * torch.sign(momentum_a)
            eta = torch.clamp(audio_adv - audio, min=-eps_a, max=eps_a)
            audio_adv = torch.clamp(audio + eta, -1.0, 1.0).detach()
            
    return frame_adv, audio_adv

# Function to evaluate accuracy under attack
def evaluate_attack(model, loader, attack_fn, eps_v, eps_a, attack_mode='both'):
    model.eval()
    correct_clean = 0
    correct_adv = 0
    total = 0
    
    for batch in loader:
        frame = batch['frame'].to(config.device)
        audio = batch['audio'].to(config.device)
        label = batch['label'].to(config.device)
        
        # Generate perturbed inputs
        frame_adv, audio_adv = attack_fn(model, frame, audio, label, eps_v, eps_a, attack_mode)
        
        with torch.no_grad():
            # Clean inference
            preds, _, _ = model(frame, audio)
            _, predicted = torch.max(preds, 1)
            correct_clean += (predicted == label).sum().item()
            
            # Adversarial inference
            preds_adv, _, _ = model(frame_adv, audio_adv)
            _, predicted_adv = torch.max(preds_adv, 1)
            correct_adv += (predicted_adv == label).sum().item()
            
        total += label.size(0)
        
    return 100. * correct_clean / total, 100. * correct_adv / total

# Run FGSM attack evaluation (visual budget=0.012, acoustic budget=0.012)
eps_v, eps_a = 0.012, 0.012
print(f"--- Evaluating Model under FGSM Attack (eps_v={eps_v}, eps_a={eps_a}) ---")
for mode in ['visual', 'audio', 'both']:
    clean_acc, adv_acc = evaluate_attack(net_wrapper, val_loader, fgsm_attack, eps_v, eps_a, attack_mode=mode)
    print(f"Attack Target: {mode:7s} | Clean Acc: {clean_acc:.2f}% | Adv Acc: {adv_acc:.2f}% (Drop: {clean_acc - adv_acc:.2f}%)")

# --- CELL 11 (markdown) ---
## Phase 4: Sparse Coding Defense (ISTA & Feature Memory Banks)

### Methodology
1. **Feature Memory Banks**: We gather clean training features for both visual and audio modalities ($D_v$ and $D_a$) of shape $512 \times K$ (where $K = 1024$). These represent the dictionaries of clean unimodal embeddings.
2. **ISTA sparse reconstruction**: Under attack, features $f^{adv}_v$ and $f^{adv}_a$ contain adversarial noise. We solve the Lasso sparse coding problem to find sparse representation coefficients:
   $$\min_{\alpha} \|f^{adv} - D \alpha\|_2^2 + \lambda \|\alpha\|_1$$
   This is solved via the **Iterative Shrinkage-Thresholding Algorithm (ISTA)**.
3. **Denoised feature classification**: We compute reconstructed clean features $f^* = D \alpha$ and classify using a blended combination of reconstructed and original features to restore robustness.

# --- CELL 12 (code) ---
# 1. Collect clean training features to build memory bank dictionaries (Dv and Da)
def build_dictionaries(model, loader, K=1024):
    model.eval()
    feats_v = []
    feats_a = []
    
    with torch.no_grad():
        for batch in loader:
            frame = batch['frame'].to(config.device)
            audio = batch['audio'].to(config.device)
            _, f_v, f_a = model(frame, audio)
            feats_v.append(f_v)
            feats_a.append(f_a)
            if len(feats_v) * loader.batch_size >= K:
                break
                
    # Stack and truncate to first K entries
    D_v = torch.cat(feats_v, dim=0)[:K].t().detach()
    D_a = torch.cat(feats_a, dim=0)[:K].t().detach()
    
    # Normalize dictionary atoms
    D_v = F.normalize(D_v, p=2, dim=0)
    D_a = F.normalize(D_a, p=2, dim=0)
    return D_v, D_a

print("Gathering training features to build visual and audio dictionaries...")
D_v, D_a = build_dictionaries(net_wrapper, train_loader, K=32) # Small dictionary size for demo
print("Dictionary shapes:")
print("  D_v shape (Visual dictionary):", D_v.shape)
print("  D_a shape (Audio dictionary): ", D_a.shape)

# 2. Wrap network with ISTA-based sparse coding reconstruction defense
class DefendedNetWrapper(nn.Module):
    def __init__(self, net_sound, net_frame, net_classifier, D_v, D_a, alpha_v=1e-3, alpha_a=1e-3, a=0.5):
        super(DefendedNetWrapper, self).__init__()
        self.net_sound = net_sound
        self.net_frame = net_frame
        self.net_classifier = net_classifier
        self.D_v = D_v
        self.D_a = D_a
        self.alpha_v = alpha_v
        self.alpha_a = alpha_a
        self.a = a  # Feature blending ratio
        
    def shrink(self, x, threshold):
        return torch.sign(x) * torch.clamp(torch.abs(x) - threshold, min=0.)
        
    def ISTA(self, D, x, alpha, lamb=0.1, max_iter=200):
        # x: (512, B) - features to reconstruct
        # D: (512, K) - dictionary
        device = x.device
        h = torch.zeros(D.size(1), x.size(1), device=device)
        
        # Ensure gradient step size is valid by computing max eigenvalue of D^T * D
        DtD = torch.mm(D.t(), D)
        L = torch.linalg.eigvalsh(DtD).max().item()
        if alpha * L > 1.0:
            alpha = 0.99 / L
            
        for _ in range(max_iter):
            h_prime = h
            grad = torch.mm(D.t(), torch.mm(D, h) - x)
            h = h - alpha * grad
            h = self.shrink(h, alpha * lamb)
            if torch.norm(h - h_prime) < 0.001:
                break
        return h

    def forward(self, frame, audio):
        # Unimodal feature extraction
        feat_frame = self.net_frame(frame)
        feat_sound = self.net_sound(audio)
        
        # Sparse representation reconstruction via ISTA (input dimension: 512, B)
        x_v = feat_frame.permute(1, 0)
        x_a = feat_sound.permute(1, 0)
        
        A_v = self.ISTA(self.D_v, x_v, self.alpha_v)
        A_a = self.ISTA(self.D_a, x_a, self.alpha_a)
        
        # Denoised reconstructed features
        feat_frame_rec = torch.mm(self.D_v, A_v).permute(1, 0)
        feat_sound_rec = torch.mm(self.D_a, A_a).permute(1, 0)
        
        # Blend reconstructed clean features with original features
        feat_frame_defended = feat_frame_rec * self.a + feat_frame * (1.0 - self.a)
        feat_sound_defended = feat_sound_rec * self.a + feat_sound * (1.0 - self.a)
        
        # Event classification
        pred = self.net_classifier(feat_frame_defended, feat_sound_defended)
        return pred, feat_frame_defended, feat_sound_defended

# Create defended model wrapper (sparse step sizes matches training scripts)
defended_model = DefendedNetWrapper(
    net_sound, net_frame, net_classifier, 
    D_v, D_a, 
    alpha_v=2e-6, alpha_a=7e-7, 
    a=0.5
).to(config.device)

# 3. Verify and compare standard vs defended models under multimodal attacks
print("--- Evaluating Defended Model under FGSM Attack (eps_v=0.012, eps_a=0.012) ---")
for mode in ['visual', 'audio', 'both']:
    # Note: When generating attacks against the defended model, gradients flow back 
    # through the ISTA reconstruction (which is fully differentiable in PyTorch)
    clean_acc, adv_acc = evaluate_attack(defended_model, val_loader, fgsm_attack, eps_v, eps_a, attack_mode=mode)
    print(f"Defended Target: {mode:7s} | Clean Acc: {clean_acc:.2f}% | Adv Acc: {adv_acc:.2f}%")

# --- CELL 13 (markdown) ---
## Phase 5: Advanced Visualizations (Figures 3, 4, and 5)
In this phase, we generate three key plots from the paper:
1. **Figure 3**: Robustness curves comparing standard fusion vs. sparse coding defense across a range of budgets $\epsilon$.
2. **Figure 4**: Weakly-supervised sound source localization heatmap overlay showing how visual and audio attacks disrupt localization.
3. **Figure 5**: t-SNE scatter plots illustrating visual and audio embedding alignment w/o and w/ sparse coding defense.

# --- CELL 14 (code) ---
# --- Figure 3: Adversarial Robustness Curves ---
print("\n--- Running Phase 5: Figure 3 Robustness Curves Evaluation ---")

epsilons = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
modes = ['visual', 'audio', 'both']

standard_results = {mode: [] for mode in modes}
defended_results = {mode: [] for mode in modes}

for eps in epsilons:
    print(f"Evaluating epsilon={eps:.3f}...")
    for mode in modes:
        _, std_acc = evaluate_attack(net_wrapper, val_loader, fgsm_attack, eps, eps, attack_mode=mode)
        standard_results[mode].append(std_acc)
        
        _, def_acc = evaluate_attack(defended_model, val_loader, fgsm_attack, eps, eps, attack_mode=mode)
        defended_results[mode].append(def_acc)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# (a) Visual Attack
axes[0].plot(epsilons, standard_results['visual'], 'o-', label='Standard Model', color='red')
axes[0].plot(epsilons, defended_results['visual'], 's-', label='Defended Model (ISTA)', color='blue')
axes[0].set_title("Visual Modality Attack")
axes[0].set_xlabel("Perturbation Budget ε")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend()
axes[0].grid(True)

# (b) Audio Attack
axes[1].plot(epsilons, standard_results['audio'], 'o-', label='Standard Model', color='red')
axes[1].plot(epsilons, defended_results['audio'], 's-', label='Defended Model (ISTA)', color='blue')
axes[1].set_title("Audio Modality Attack")
axes[1].set_xlabel("Perturbation Budget ε")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend()
axes[1].grid(True)

# (c) Audio-Visual Joint Attack
axes[2].plot(epsilons, standard_results['both'], 'o-', label='Standard Model (AV)', color='red')
axes[2].plot(epsilons, defended_results['both'], 's-', label='Defended Model (ISTA)', color='blue')
axes[2].set_title("Joint Audio-Visual Attack")
axes[2].set_xlabel("Perturbation Budget ε")
axes[2].set_ylabel("Accuracy (%)")
axes[2].legend()
axes[2].grid(True)

plt.suptitle("Figure 3: Adversarial Robustness vs. Perturbation Budget ε", fontsize=14)
plt.tight_layout()
plt.show()

# --- CELL 15 (code) ---
# --- Figure 4: Sound Source Localization Visualizer ---
print("\n--- Running Phase 5: Figure 4 Sound Source Localization visualizer ---")

# Select a validation batch to compute similarity map
sample_batch = next(iter(val_loader))
frame = sample_batch['frame'][:1].to(config.device)
audio = sample_batch['audio'][:1].to(config.device)
label = sample_batch['label'][:1].to(config.device)

net_wrapper.eval()
with torch.no_grad():
    _, feat_frame_pooled, feat_sound = net_wrapper(frame, audio)
    feat_frame_map = net_frame(frame, pool=False) # shape: [1, 512, 7, 7]

def compute_localization_heatmap(f_a, f_v_map):
    f_a_norm = F.normalize(f_a, p=2, dim=-1)
    f_v_map_norm = F.normalize(f_v_map, p=2, dim=1)
    similarity = torch.sum(f_v_map_norm * f_a_norm.view(1, 512, 1, 1), dim=1)
    heatmap = similarity[0].cpu().numpy()
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap

# Apply standard FGSM to perturb modalities
eps_v, eps_a = 0.03, 0.03
frame_adv_v, audio_adv_v = fgsm_attack(net_wrapper, frame, audio, label, eps_v, 0.0, 'visual')
frame_adv_a, audio_adv_a = fgsm_attack(net_wrapper, frame, audio, label, 0.0, eps_a, 'audio')
frame_adv_both, audio_adv_both = fgsm_attack(net_wrapper, frame, audio, label, eps_v, eps_a, 'both')

# Generate feature maps under attacks
with torch.no_grad():
    # 1. Clean
    heatmap_clean = compute_localization_heatmap(feat_sound, feat_frame_map)
    # 2. Visual attack
    _, _, feat_sound_va = net_wrapper(frame_adv_v, audio)
    feat_frame_map_va = net_frame(frame_adv_v, pool=False)
    heatmap_va = compute_localization_heatmap(feat_sound_va, feat_frame_map_va)
    # 3. Audio attack
    _, _, feat_sound_aa = net_wrapper(frame, audio_adv_a)
    feat_frame_map_aa = net_frame(frame, pool=False)
    heatmap_aa = compute_localization_heatmap(feat_sound_aa, feat_frame_map_aa)
    # 4. Joint attack
    _, _, feat_sound_both = net_wrapper(frame_adv_both, audio_adv_both)
    feat_frame_map_both = net_frame(frame_adv_both, pool=False)
    heatmap_both = compute_localization_heatmap(feat_sound_both, feat_frame_map_both)

def plot_overlay(ax, img_tensor, heatmap, title):
    img = inv_norm_tensor(img_tensor)[0].cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img, 0, 1)
    
    heatmap_resized = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
    heatmap_resized = np.array(heatmap_resized) / 255.0
    
    color_heatmap = plt.cm.jet(heatmap_resized)[..., :3]
    overlay = 0.6 * img + 0.4 * color_heatmap
    overlay = np.clip(overlay, 0, 1)
    
    ax.imshow(overlay)
    ax.set_title(title)
    ax.axis('off')

fig, axes = plt.subplots(2, 2, figsize=(10, 10))
plot_overlay(axes[0, 0], frame, heatmap_clean, "Clean Frame + Clean Audio")
plot_overlay(axes[0, 1], frame_adv_v, heatmap_va, "Attacked Frame (Visual Attack)")
plot_overlay(axes[1, 0], frame, heatmap_aa, "Attacked Audio (Audio Attack)")
plot_overlay(axes[1, 1], frame_adv_both, heatmap_both, "Joint Audio-Visual Attack")

plt.suptitle("Figure 4: Sound Source Localization Map Overlay", fontsize=14)
plt.tight_layout()
plt.show()

# --- CELL 16 (code) ---
# --- Figure 5: t-SNE Embeddings Visualizer ---
print("\n--- Running Phase 5: Figure 5 t-SNE Embeddings Visualization ---")

try:
    from sklearn.manifold import TSNE
    has_sklearn = True
except ImportError:
    print("Warning: scikit-learn is not installed. Skipping t-SNE projection.")
    has_sklearn = False

if has_sklearn:
    model_std = net_wrapper
    model_def = defended_model
    
    model_std.eval()
    model_def.eval()
    
    std_feats_v, std_feats_a, std_labels = [], [], []
    def_feats_v, def_feats_a = [], []
    
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            frame = batch['frame'].to(config.device)
            audio = batch['audio'].to(config.device)
            label = batch['label'].to(config.device)
            
            _, f_v_std, f_a_std = model_std(frame, audio)
            std_feats_v.append(f_v_std.cpu().numpy())
            std_feats_a.append(f_a_std.cpu().numpy())
            std_labels.append(label.cpu().numpy())
            
            _, f_v_def, f_a_def = model_def(frame, audio)
            def_feats_v.append(f_v_def.cpu().numpy())
            def_feats_a.append(f_a_def.cpu().numpy())
            
            count += frame.size(0)
            if count >= 80:
                break
                
    std_feats_v = np.concatenate(std_feats_v, axis=0)[:80]
    std_feats_a = np.concatenate(std_feats_a, axis=0)[:80]
    std_labels = np.concatenate(std_labels, axis=0)[:80]
    
    def_feats_v = np.concatenate(def_feats_v, axis=0)[:80]
    def_feats_a = np.concatenate(def_feats_a, axis=0)[:80]
    
    std_combined = np.concatenate([std_feats_v, std_feats_a], axis=0)
    def_combined = np.concatenate([def_feats_v, def_feats_a], axis=0)
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=15)
    std_2d = tsne.fit_transform(std_combined)
    def_2d = tsne.fit_transform(def_combined)
    
    std_2d_v, std_2d_a = std_2d[:80], std_2d[80:]
    def_2d_v, def_2d_a = def_2d[:80], def_2d[80:]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    unique_labels = np.unique(std_labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
    label_to_color = {lbl: colors[i] for i, lbl in enumerate(unique_labels)}
    
    # Subplot (a)
    for lbl in unique_labels:
        idx = (std_labels == lbl)
        c = label_to_color[lbl]
        category_name = config.categories[lbl] if lbl < len(config.categories) else f"Class {lbl}"
        ax1.scatter(std_2d_v[idx, 0], std_2d_v[idx, 1], marker='^', color=c, s=50, label=f"{category_name} (V)")
        ax1.scatter(std_2d_a[idx, 0], std_2d_a[idx, 1], marker='o', color=c, s=50, label=f"{category_name} (A)")
        
    ax1.set_title("(a) w/o Defense (Standard Late Fusion Embedding space)")
    ax1.grid(True)
    
    # Subplot (b)
    for lbl in unique_labels:
        idx = (std_labels == lbl)
        c = label_to_color[lbl]
        category_name = config.categories[lbl] if lbl < len(config.categories) else f"Class {lbl}"
        ax2.scatter(def_2d_v[idx, 0], def_2d_v[idx, 1], marker='^', color=c, s=50, label=f"{category_name} (V)")
        ax2.scatter(def_2d_a[idx, 0], def_2d_a[idx, 1], marker='o', color=c, s=50, label=f"{category_name} (A)")
        
    ax2.set_title("(b) w/ ISTA Defense (Embedding space reconstruction)")
    ax2.grid(True)
    
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles[:8], labels[:8], loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.05))
    
    plt.suptitle("Figure 5: t-SNE Embeddings Alignment (▲: Visual, ●: Audio)", fontsize=14)
    plt.tight_layout()
    plt.show()

