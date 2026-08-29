import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from dataset import denormalize_tensor


def apply_cam_masks(frames_tensor, heatmaps, threshold=0.5):
    heatmaps = heatmaps.to(frames_tensor.device)

    important_mask     = (heatmaps >= threshold).float().unsqueeze(1)
    non_important_mask = 1.0 - important_mask

    important_region_frames     = frames_tensor * important_mask
    non_important_region_frames = frames_tensor * non_important_mask

    return important_region_frames, non_important_region_frames


def plot_cam_masks_full(frames_tensor, heatmaps, important_frames, non_important_frames, plot_dir, num_display=6):
    os.makedirs(plot_dir, exist_ok=True)

    display_images       = denormalize_tensor(frames_tensor).detach().cpu()
    important_images     = denormalize_tensor(important_frames).detach().cpu()
    non_important_images = denormalize_tensor(non_important_frames).detach().cpu()
    heatmaps             = heatmaps.detach().cpu()
    num_frames           = min(num_display, display_images.shape[0])

    plt.figure(figsize=(18, 10))

    for idx in range(num_frames):
        original      = display_images[idx].permute(1, 2, 0).numpy()
        heatmap_color = cm.jet(heatmaps[idx].numpy())[:, :, :3]
        overlay       = np.clip(0.55 * original + 0.45 * heatmap_color, 0, 1)
        important     = important_images[idx].permute(1, 2, 0).numpy()
        non_important = non_important_images[idx].permute(1, 2, 0).numpy()

        for row, image, title in [
            (0, original,      "Original"),
            (1, overlay,       "CAM Overlay"),
            (2, important,     "Important"),
            (3, non_important, "Non-Important"),
        ]:
            plt.subplot(4, num_frames, idx + 1 + row * num_frames)
            plt.imshow(image)
            plt.title(title)
            plt.axis("off")

    plt.suptitle("CAM-Guided Masking", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "cam_guided_masking.png"), dpi=200, bbox_inches="tight")
    plt.show()
