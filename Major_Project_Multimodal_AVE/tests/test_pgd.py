import torch
import torch.nn as nn
import time

# Define ANet and Resnet skeletons
class ANet(nn.Module):
    def __init__(self):
        super(ANet, self).__init__()
        self.features = nn.Conv1d(1, 512, kernel_size=3, stride=2, padding=1)
    def forward(self, x):
        return torch.nn.functional.adaptive_max_pool1d(self.features(x), 1).view(x.size(0), 512)

class Unimodal_V(nn.Module):
    def __init__(self):
        super(Unimodal_V, self).__init__()
        self.features = nn.Conv2d(3, 512, kernel_size=3, padding=1)
        self.fc = nn.Linear(512, 28)
    def forward(self, frame, audio):
        feat = torch.nn.functional.adaptive_max_pool2d(self.features(frame), 1).view(frame.size(0), 512)
        return self.fc(feat), feat, torch.zeros(frame.size(0), 512)

model_v = Unimodal_V()

def inv_norm_tensor(x):
    return x
def norm_tensor(x):
    return x

def pgd_attack(model, frame, audio, label, eps_v, eps_a, attack_mode='both', steps=10):
    alpha_v = eps_v / 8.0
    alpha_a = eps_a / 8.0
    
    frame_adv = frame.clone().detach()
    audio_adv = audio.clone().detach()
    
    for i in range(steps):
        # DETACH to avoid graph growth
        frame_adv = frame_adv.detach()
        audio_adv = audio_adv.detach()
        frame_adv.requires_grad = True
        audio_adv.requires_grad = True
        
        preds, _, _ = model(frame_adv, audio_adv)
        loss = nn.CrossEntropyLoss()(preds, label)
        model.zero_grad()
        loss.backward()
        
        if attack_mode in ['both', 'visual'] and eps_v > 0 and frame_adv.grad is not None:
            frame_adv_unnorm = inv_norm_tensor(frame_adv.detach())
            frame_unnorm = inv_norm_tensor(frame)
            grad_sign = torch.sign(frame_adv.grad.data)
            frame_adv_unnorm = frame_adv_unnorm + alpha_v * grad_sign
            eta = torch.clamp(frame_adv_unnorm - frame_unnorm, min=-eps_v, max=eps_v)
            frame_adv_unnorm = torch.clamp(frame_unnorm + eta, 0.0, 1.0)
            frame_adv = norm_tensor(frame_adv_unnorm).detach()
            
        if attack_mode in ['both', 'audio'] and eps_a > 0 and audio_adv.grad is not None:
            grad_sign = torch.sign(audio_adv.grad.data)
            audio_adv = audio_adv.detach() + alpha_a * grad_sign
            eta = torch.clamp(audio_adv - audio, min=-eps_a, max=eps_a)
            audio_adv = torch.clamp(audio + eta, -1.0, 1.0).detach()
            
    return frame_adv, audio_adv

frame = torch.randn(8, 3, 224, 224)
audio = torch.randn(8, 1, 65535)
label = torch.randint(0, 28, (8,))

print("Running PGD attack with detaching...")
t0 = time.time()
fv, av = pgd_attack(model_v, frame, audio, label, 0.012, 0.012, 'both', steps=10)
print("Completed in", time.time() - t0, "seconds.")
