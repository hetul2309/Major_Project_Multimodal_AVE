import os
import sys
import torch
import torch.nn as nn
import torchvision
import time
from torch.utils.data import DataLoader

# Add path if necessary
sys.path.append(os.getcwd())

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

# Let's import AVDataset from implement.ipynb by reading it or writing it here
# Wait! Since we have a real dataset loader in implement.ipynb, let's look at how it loads audio
# If librosa is not installed, it uses a dummy loader or raises warning.
# Let's import AVDataset from our notebook directly using a script that runs it,
# or write a dummy loader that returns random tensors but has the same size so we check speed of model + loss.backward().
# Since we just want to check model + loss.backward() speed, random tensors are perfect!
class DummyAVDataset(torch.utils.data.Dataset):
    def __init__(self, size=80):
        self.size = size
    def __len__(self):
        return self.size
    def __getitem__(self, idx):
        return {
            'frame': torch.randn(3, 224, 224),
            'audio': torch.randn(1, 65535),
            'label': torch.randint(0, 28, (1,)).squeeze().long()
        }

val_loader = DataLoader(DummyAVDataset(80), batch_size=8, shuffle=False)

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

print("Starting evaluation loop...")
eps_v, eps_a = 0.012, 0.012
for mode in ['audio', 'visual', 'both']:
    t0 = time.time()
    _, acc_a = evaluate_attack(model_a, val_loader, fgsm_attack, eps_v, eps_a, attack_mode=mode)
    print(f"model_a {mode} evaluated in {time.time()-t0:.2f}s")
    
    t0 = time.time()
    _, acc_v = evaluate_attack(model_v, val_loader, fgsm_attack, eps_v, eps_a, attack_mode=mode)
    print(f"model_v {mode} evaluated in {time.time()-t0:.2f}s")
