import torch
import torch.nn as nn
import torchvision.models as models


def build_resnet18_ucf101(num_classes, device):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    return model


def save_model_checkpoint(model, class_names, class_to_idx, config, best_validation_accuracy):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "config": config,
        "best_validation_accuracy": best_validation_accuracy,
    }
    torch.save(checkpoint, config["model_save_path"])
    print("Checkpoint saved to:", config["model_save_path"])


def load_model_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    loaded_model = build_resnet18_ucf101(len(checkpoint["class_names"]), device)
    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.eval()
    return loaded_model, checkpoint
