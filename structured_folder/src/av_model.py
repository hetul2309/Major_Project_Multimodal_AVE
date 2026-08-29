import torch
import torch.nn as nn
import torchvision.models as models


class AudioBranch(nn.Module):
    def __init__(self, output_dim=256):
        super(AudioBranch, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim),
            nn.ReLU(),
        )

    def forward(self, mel):
        x = self.cnn(mel)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class VisualBranch(nn.Module):
    def __init__(self, output_dim=256):
        super(VisualBranch, self).__init__()

        weights    = models.ResNet18_Weights.IMAGENET1K_V1
        resnet     = models.resnet18(weights=weights)

        for param in resnet.parameters():
            param.requires_grad = False

        self.backbone  = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Sequential(
            nn.Linear(resnet.fc.in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim),
            nn.ReLU(),
        )

    def forward(self, frames):
        x = self.backbone(frames)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class FusionMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(FusionMLP, self).__init__()

        self.fusion = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.fusion(x)


class AVResNet18(nn.Module):
    def __init__(self, num_classes, visual_dim=256, audio_dim=256):
        super(AVResNet18, self).__init__()

        self.visual_branch = VisualBranch(output_dim=visual_dim)
        self.audio_branch  = AudioBranch(output_dim=audio_dim)
        self.fusion        = FusionMLP(
            input_dim  = visual_dim + audio_dim,
            num_classes = num_classes,
        )

    def forward(self, frames, mel):
        visual_features = self.visual_branch(frames)
        audio_features  = self.audio_branch(mel)
        fused           = torch.cat([visual_features, audio_features], dim=1)
        output          = self.fusion(fused)
        return output

    def forward_visual_only(self, frames):
        visual_features = self.visual_branch(frames)
        audio_features  = torch.zeros(
            frames.size(0), self.audio_branch.fc[-2].out_features,
            device=frames.device
        )
        fused  = torch.cat([visual_features, audio_features], dim=1)
        output = self.fusion(fused)
        return output

    def forward_audio_only(self, mel):
        audio_features  = self.audio_branch(mel)
        visual_features = torch.zeros(
            mel.size(0), self.visual_branch.fc[-2].out_features,
            device=mel.device
        )
        fused  = torch.cat([visual_features, audio_features], dim=1)
        output = self.fusion(fused)
        return output


def build_av_resnet18(num_classes, device):
    model = AVResNet18(num_classes=num_classes)
    model = model.to(device)

    visual_params = sum(
        p.numel() for p in model.visual_branch.parameters()
        if p.requires_grad
    )
    audio_params  = sum(
        p.numel() for p in model.audio_branch.parameters()
        if p.requires_grad
    )
    fusion_params = sum(
        p.numel() for p in model.fusion.parameters()
        if p.requires_grad
    )
    total_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model: AVResNet18")
    print("  Visual branch trainable params :", visual_params)
    print("  Audio branch trainable params  :", audio_params)
    print("  Fusion MLP trainable params    :", fusion_params)
    print("  Total trainable params         :", total_params)
    print("  ResNet18 backbone is FROZEN (pretrained ImageNet weights)")

    return model


def save_av_checkpoint(model, class_names, class_to_idx, config, best_val_accuracy):
    checkpoint = {
        "model_state_dict":    model.state_dict(),
        "class_names":         class_names,
        "class_to_idx":        class_to_idx,
        "config":              config,
        "best_val_accuracy":   best_val_accuracy,
        "num_classes":         len(class_names),
    }
    save_path = config["model_save_path"]
    torch.save(checkpoint, save_path)
    print("AV checkpoint saved to:", save_path)


def load_av_checkpoint(checkpoint_path, device):
    checkpoint  = torch.load(checkpoint_path, map_location=device)
    num_classes = checkpoint["num_classes"]
    model       = build_av_resnet18(num_classes, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint