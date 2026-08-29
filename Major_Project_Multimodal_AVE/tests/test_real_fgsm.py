import os
import sys
import torch
import torch.nn as nn
import torchvision
import time
import csv
import random
import numpy as np
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

# Reconfigure stdout to use utf-8 to prevent windows encoding crashes on print
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Define Config
class Config:
    arch_frame = 'resnet18'
    arch_sound = 'anet'
    arch_classifier = 'concat'
    img_pool = 'maxpool'
    cls_num = 28
    categories = ["Church_bell", "Male_speech", "Bark", "airplane", "Race_car", "Female_speech", 
                  "Helicopter", "Violin", "Flute", "Ukulele", "Frying", "Truck", "Shofar", 
                  "Motorcycle", "Chainsaw", "Acoustic_guitar", "Train_horn", "Clock", "Banjo", 
                  "Goat", "Baby_cry", "Bus", "Cat", "Horse", "Toilet_flush", "Rodents", 
                  "Accordion", "Mandolin"]
    audio_path = "./data/audio"
    frame_path = "./data/frames"
    list_train = "./data/train_AVE.csv"
    list_val = "./data/val_AVE.csv"
    num_frames = 1
    stride_frames = 8
    frameRate = 8
    imgSize = 224
    audLen = 65535
    audRate = 11025
    batch_size = 8
    num_epoch = 1
    lr_frame = 1e-4
    lr_sound = 1e-3
    lr_classifier = 1e-3
    beta1 = 0.9
    weight_decay = 1e-4
    device = torch.device("cpu")
    workers = 0

config = Config()

# Define architectures
class ANet(nn.Module):
    def __init__(self):
        super(ANet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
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
        return torch.nn.functional.adaptive_max_pool1d(x, 1).view(b, 512)

class Resnet(nn.Module):
    def __init__(self, original_resnet, pool_type='maxpool'):
        super(Resnet, self).__init__()
        self.pool_type = pool_type
        self.features = nn.Sequential(*list(original_resnet.children())[:-1])
    def forward(self, x, pool=True):
        x = self.features(x)
        if not pool:
            return x
        if self.pool_type == 'avgpool':
            x = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        elif self.pool_type == 'maxpool':
            x = torch.nn.functional.adaptive_max_pool2d(x, 1)
        return x.view(x.size(0), x.size(1))

# Helper functions
def norm_tensor(x):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std

def inv_norm_tensor(x):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return x * std + mean

def fgsm_attack(model, frame, audio, label, eps_v, eps_a, attack_mode='both'):
    frame_adv = frame.clone().detach()
    audio_adv = audio.clone().detach()
    frame_adv.requires_grad = True
    audio_adv.requires_grad = True
    
    preds, _, _ = model(frame_adv, audio_adv)
    loss = nn.CrossEntropyLoss()(preds, label)
    model.zero_grad()
    loss.backward()
    
    if attack_mode in ['both', 'visual'] and eps_v > 0 and frame_adv.grad is not None:
        frame_unnorm = inv_norm_tensor(frame.clone().detach())
        grad_sign = torch.sign(frame_adv.grad.data)
        frame_adv_unnorm = frame_unnorm + eps_v * grad_sign
        frame_adv_unnorm = torch.clamp(frame_adv_unnorm, 0.0, 1.0)
        frame_adv = norm_tensor(frame_adv_unnorm)
        
    if attack_mode in ['both', 'audio'] and eps_a > 0 and audio_adv.grad is not None:
        grad_sign = torch.sign(audio_adv.grad.data)
        audio_adv = audio.clone().detach() + eps_a * grad_sign
        audio_adv = torch.clamp(audio_adv, -1.0, 1.0)
        
    return frame_adv.detach(), audio_adv.detach()

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

class AVDataset(Dataset):
    def __init__(self, list_sample_path, opt, split='train', synthetic=False):
        self.num_frames = opt.num_frames
        self.stride_frames = opt.stride_frames
        self.fps = opt.frameRate
        self.imgSize = opt.imgSize
        self.audRate = opt.audRate
        self.audLen = opt.audLen
        self.split = split
        self.audio_path = opt.audio_path
        self.frame_path = opt.frame_path
        self.categories = opt.categories
        self.synthetic = synthetic
        
        # Check and load CSV samples
        self.list_sample = []
        if not self.synthetic and os.path.exists(list_sample_path):
            with open(list_sample_path, 'r') as f:
                for row in csv.reader(f, delimiter=','):
                    if len(row) >= 2:
                        self.list_sample.append(row)
        else:
            self.synthetic = True
            
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        self.transform = transforms.Compose([
            transforms.Resize(self.imgSize, Image.BICUBIC),
            transforms.CenterCrop(self.imgSize),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

    def __len__(self):
        return len(self.list_sample)
        
    def encode_label(self, class_name):
        id_to_idx = {name: idx for idx, name in enumerate(self.categories)}
        return torch.tensor(id_to_idx.get(class_name, 0)).long()
        
    def _load_audio(self, path, center_timestamp):
        if not os.path.exists(path) or not HAS_LIBROSA:
            return torch.zeros(1, self.audLen)
        try:
            audio_raw, rate = librosa.load(path, sr=None, mono=True)
            audSec = self.audLen / self.audRate
            if audio_raw.shape[0] < rate * audSec:
                n = int(rate * audSec / audio_raw.shape[0]) + 1
                audio_raw = np.tile(audio_raw, n)
            if rate > self.audRate:
                audio_raw = librosa.resample(audio_raw, rate, self.audRate)
                
            len_raw = audio_raw.shape[0]
            center = int(center_timestamp * self.audRate)
            start = max(0, center - self.audLen // 2)
            end = min(len_raw, center + self.audLen // 2)
            
            audio = np.zeros(self.audLen, dtype=np.float32)
            audio[self.audLen//2-(center-start): self.audLen//2+(end-center)] = audio_raw[start:end]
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
        path_audioN, path_frameN, count_framesN = self.list_sample[index]
        cls = path_audioN.split('/')[1]
        label = self.encode_label(cls)
        
        idx_margin = max(int(self.fps * 3), (self.num_frames // 2) * self.stride_frames)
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
            'label': label
        }

val_dataset = AVDataset(config.list_val, config, split='val', synthetic=False)
val_dataset.list_sample = val_dataset.list_sample[:80]
val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.workers)

class Unimodal_A(nn.Module):
    def __init__(self, net_sound, cls_num):
        super(Unimodal_A, self).__init__()
        self.net_sound = net_sound
        self.fc = nn.Linear(512, cls_num)
    def forward(self, frame, audio):
        feat_sound = self.net_sound(audio)
        pred = self.fc(feat_sound)
        return pred, torch.zeros(audio.size(0), 512, device=audio.device), feat_sound

class Unimodal_V(nn.Module):
    def __init__(self, net_frame, cls_num):
        super(Unimodal_V, self).__init__()
        self.net_frame = net_frame
        self.fc = nn.Linear(512, cls_num)
    def forward(self, frame, audio):
        feat_frame = self.net_frame(frame)
        pred = self.fc(feat_frame)
        return pred, feat_frame, torch.zeros(frame.size(0), 512, device=frame.device)

# Instantiate models
net_sound_a = ANet()
model_a = Unimodal_A(net_sound_a, config.cls_num).to(config.device)

original_resnet = torchvision.models.resnet18(pretrained=True)
net_frame_v = Resnet(original_resnet, pool_type=config.img_pool)
model_v = Unimodal_V(net_frame_v, config.cls_num).to(config.device)

def evaluate_attack(model, loader, attack_fn, eps_v, eps_a, attack_mode='both'):
    model.eval()
    correct_clean = 0
    correct_adv = 0
    total = 0
    
    for batch_idx, batch in enumerate(loader):
        t_batch = time.time()
        frame = batch['frame'].to(config.device)
        audio = batch['audio'].to(config.device)
        label = batch['label'].to(config.device)
        
        # Generate perturbed inputs
        frame_adv, audio_adv = attack_fn(model, frame, audio, label, eps_v, eps_a, attack_mode)
        
        with torch.no_grad():
            preds, _, _ = model(frame, audio)
            _, predicted = torch.max(preds, 1)
            correct_clean += (predicted == label).sum().item()
            
            preds_adv, _, _ = model(frame_adv, audio_adv)
            _, predicted_adv = torch.max(preds_adv, 1)
            correct_adv += (predicted_adv == label).sum().item()
            
        total += label.size(0)
        print(f"  Batch {batch_idx+1}/{len(loader)} evaluated in {time.time()-t_batch:.2f}s")
        
    return 100. * correct_clean / total, 100. * correct_adv / total

print("Starting real data evaluation loop...")
eps_v, eps_a = 0.012, 0.012
for mode in ['audio', 'visual', 'both']:
    print(f"Evaluating model_a under {mode} attack...")
    t0 = time.time()
    _, acc_a = evaluate_attack(model_a, val_loader, fgsm_attack, eps_v, eps_a, attack_mode=mode)
    print(f"model_a {mode} evaluated in {time.time()-t0:.2f}s total")
    
    print(f"Evaluating model_v under {mode} attack...")
    t0 = time.time()
    _, acc_v = evaluate_attack(model_v, val_loader, fgsm_attack, eps_v, eps_a, attack_mode=mode)
    print(f"model_v {mode} evaluated in {time.time()-t0:.2f}s total")
