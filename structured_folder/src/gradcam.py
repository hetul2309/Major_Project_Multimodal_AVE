import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from dataset import denormalize_tensor


def compute_gradcam(model, frames_tensor, target_class_indices=None, target_layer=None):
    model.eval()

    if target_layer is None:
        target_layer = model.layer4[-1].conv2

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle  = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        frames_tensor = frames_tensor.detach().clone()
        frames_tensor.requires_grad_(True)

        model.zero_grad()
        logits = model(frames_tensor)

        if target_class_indices is None:
            target_class_indices = torch.argmax(logits, dim=1)
        else:
            target_class_indices = target_class_indices.to(frames_tensor.device)

        target_scores = logits.gather(1, target_class_indices.view(-1, 1)).sum()
        target_scores.backward()

        feature_maps  = activations[0]
        gradient_maps = gradients[0]

        weights = gradient_maps.mean(dim=(2, 3), keepdim=True)
        cams    = torch.sum(weights * feature_maps, dim=1)
        cams    = F.relu(cams)

        resized_heatmaps = F.interpolate(
            cams.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        min_values = resized_heatmaps.view(resized_heatmaps.size(0), -1).min(dim=1)[0].view(-1, 1, 1)
        max_values = resized_heatmaps.view(resized_heatmaps.size(0), -1).max(dim=1)[0].view(-1, 1, 1)
        normalized_heatmaps = (resized_heatmaps - min_values) / (max_values - min_values + 1e-8)

    finally:
        forward_handle.remove()
        backward_handle.remove()

    return normalized_heatmaps.detach()


def plot_gradcam_overlay(frames_tensor, heatmaps, plot_dir, num_display=6):
    os.makedirs(plot_dir, exist_ok=True)

    display_images = denormalize_tensor(frames_tensor).detach().cpu()
    heatmaps       = heatmaps.detach().cpu()
    num_frames     = min(num_display, display_images.shape[0])

    plt.figure(figsize=(18, 6))

    for idx in range(num_frames):
        original      = display_images[idx].permute(1, 2, 0).numpy()
        heatmap_color = cm.jet(heatmaps[idx].numpy())[:, :, :3]
        overlay       = np.clip(0.55 * original + 0.45 * heatmap_color, 0, 1)

        plt.subplot(2, num_frames, idx + 1)
        plt.imshow(original)
        plt.title("Frame " + str(idx))
        plt.axis("off")

        plt.subplot(2, num_frames, idx + 1 + num_frames)
        plt.imshow(overlay)
        plt.title("Grad-CAM")
        plt.axis("off")

    plt.suptitle("Grad-CAM Visualization", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "gradcam_overlay.png"), dpi=200, bbox_inches="tight")
    plt.show()
