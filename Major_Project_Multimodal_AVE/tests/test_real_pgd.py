import torch
import torch.nn as nn
import torchvision
import time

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

def inv_norm_tensor(x):
    return x
def norm_tensor(x):
    return x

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

print("Running 1 batch of PGD attack on real ResNet18...")
t0 = time.time()
fv, av = pgd_attack(model_v, frame, audio, label, 0.012, 0.012, 'both', steps=10)
print(f"Completed in {time.time() - t0:.2f} seconds.")
