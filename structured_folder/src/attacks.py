import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataset import normalize_tensor, denormalize_tensor


def fgsm_attack(model, clean_images, labels, epsilon):
    model.eval()

    images = clean_images.detach().clone()
    labels = labels.detach().clone().to(images.device)
    images.requires_grad_(True)

    normalized_images = normalize_tensor(images)
    outputs = model(normalized_images)
    loss    = F.cross_entropy(outputs, labels)

    model.zero_grad()
    loss.backward()

    adversarial_images = images + epsilon * images.grad.sign()
    adversarial_images = torch.clamp(adversarial_images, 0, 1)

    return adversarial_images.detach()


def plot_fgsm_full(clean_images, adversarial_images, plot_dir, epsilon, num_display=6):
    os.makedirs(plot_dir, exist_ok=True)

    clean_images       = clean_images.detach().cpu()
    adversarial_images = adversarial_images.detach().cpu()
    perturbations      = (adversarial_images - clean_images).abs()
    num_frames         = min(num_display, clean_images.shape[0])

    plt.figure(figsize=(18, 8))

    for idx in range(num_frames):
        clean       = clean_images[idx].permute(1, 2, 0).numpy()
        adversarial = adversarial_images[idx].permute(1, 2, 0).numpy()
        perturbation = perturbations[idx].mean(dim=0).numpy()

        plt.subplot(3, num_frames, idx + 1)
        plt.imshow(clean)
        plt.title("Original")
        plt.axis("off")

        plt.subplot(3, num_frames, idx + 1 + num_frames)
        plt.imshow(adversarial)
        plt.title("Adversarial")
        plt.axis("off")

        plt.subplot(3, num_frames, idx + 1 + 2 * num_frames)
        plt.imshow(perturbation, cmap="hot")
        plt.title("Perturbation")
        plt.axis("off")

    plt.suptitle("FGSM Attack, epsilon=" + str(epsilon), fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "fgsm_attack.png"), dpi=200, bbox_inches="tight")
    plt.show()
