import torch
import torch.nn as nn
import time
import torchvision

class Resnet(nn.Module):
    def __init__(self, original_resnet):
        super(Resnet, self).__init__()
        self.features = nn.Sequential(*list(original_resnet.children())[:-1])
    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), x.size(1))

class Unimodal_V(nn.Module):
    def __init__(self, net_frame, cls_num):
        super(Unimodal_V, self).__init__()
        self.net_frame = net_frame
        self.fc = nn.Linear(512, cls_num)
    def forward(self, frame, audio):
        feat_frame = self.net_frame(frame)
        pred = self.fc(feat_frame)
        return pred, feat_frame, torch.zeros(frame.size(0), 512, device=frame.device)

original_resnet = torchvision.models.resnet18(pretrained=True)
net_frame_v = Resnet(original_resnet)
model_v = Unimodal_V(net_frame_v, 28)

def pgd_attack_no_detach_fix(model, frame, audio, label, eps_v, eps_a, attack_mode='both', steps=5):
    alpha_v = eps_v / 8.0
    alpha_a = eps_a / 8.0
    frame_adv = frame.clone().detach()
    audio_adv = audio.clone().detach()
    
    for step in range(steps):
        frame_adv.requires_grad = True
        audio_adv.requires_grad = True
        preds, _, _ = model(frame_adv, audio_adv)
        loss = nn.CrossEntropyLoss()(preds, label)
        model.zero_grad()
        loss.backward()
        
        # In 'audio' attack, visual modality frame_adv is not detached or updated!
        if attack_mode in ['both', 'visual'] and eps_v > 0 and frame_adv.grad is not None:
            frame_adv_unnorm = frame_adv.detach() + alpha_v * torch.sign(frame_adv.grad.data)
            frame_adv = torch.clamp(frame_adv_unnorm, -1.0, 1.0).detach()
            
        if attack_mode in ['both', 'audio'] and eps_a > 0 and audio_adv.grad is not None:
            audio_adv_unnorm = audio_adv.detach() + alpha_a * torch.sign(audio_adv.grad.data)
            audio_adv = torch.clamp(audio_adv_unnorm, -1.0, 1.0).detach()
    return frame_adv, audio_adv

def pgd_attack_with_detach_fix(model, frame, audio, label, eps_v, eps_a, attack_mode='both', steps=5):
    alpha_v = eps_v / 8.0
    alpha_a = eps_a / 8.0
    frame_adv = frame.clone().detach()
    audio_adv = audio.clone().detach()
    
    for step in range(steps):
        frame_adv = frame_adv.detach()
        audio_adv = audio_adv.detach()
        frame_adv.requires_grad = True
        audio_adv.requires_grad = True
        preds, _, _ = model(frame_adv, audio_adv)
        loss = nn.CrossEntropyLoss()(preds, label)
        model.zero_grad()
        loss.backward()
        
        if attack_mode in ['both', 'visual'] and eps_v > 0 and frame_adv.grad is not None:
            frame_adv_unnorm = frame_adv.detach() + alpha_v * torch.sign(frame_adv.grad.data)
            frame_adv = torch.clamp(frame_adv_unnorm, -1.0, 1.0).detach()
            
        if attack_mode in ['both', 'audio'] and eps_a > 0 and audio_adv.grad is not None:
            audio_adv_unnorm = audio_adv.detach() + alpha_a * torch.sign(audio_adv.grad.data)
            audio_adv = torch.clamp(audio_adv_unnorm, -1.0, 1.0).detach()
    return frame_adv, audio_adv

frame = torch.randn(8, 3, 224, 224)
audio = torch.randn(8, 1, 65535)
label = torch.randint(0, 28, (8,))

print("Running model_v under audio attack WITHOUT detach fix...")
t0 = time.time()
try:
    pgd_attack_no_detach_fix(model_v, frame, audio, label, 0.012, 0.012, 'audio', steps=5)
    print(f"WITHOUT fix completed in {time.time() - t0:.2f} seconds.")
except Exception as e:
    print("Failed WITHOUT fix:", e)

print("Running model_v under audio attack WITH detach fix...")
t0 = time.time()
try:
    pgd_attack_with_detach_fix(model_v, frame, audio, label, 0.012, 0.012, 'audio', steps=5)
    print(f"WITH fix completed in {time.time() - t0:.2f} seconds.")
except Exception as e:
    print("Failed WITH fix:", e)
