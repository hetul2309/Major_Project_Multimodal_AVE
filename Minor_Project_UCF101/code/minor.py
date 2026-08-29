import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import pandas as pd


dataset_path = "/kaggle/input/datasets/pevogam/ucf101/UCF101/UCF-101"

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}. Please verify the input path.")
else:
    print("Dataset found at:", dataset_path)
# Select one video from the dataset and plot a few frames to verify loading.
video_extensions = (".avi", ".mp4", ".mov", ".mkv")


def get_video_paths(root_dir):
    video_paths = []

    for current_dir, _, files in os.walk(root_dir):
        for file_name in files:
            if file_name.lower().endswith(video_extensions):
                video_paths.append(os.path.join(current_dir, file_name))

    return sorted(video_paths)


video_paths = get_video_paths(dataset_path)

if len(video_paths) == 0:
    raise FileNotFoundError(f"No video files found inside: {dataset_path}")

selected_video_path = video_paths[0]
print("Selected video:", selected_video_path)


def uniform_temporal_sampling(video_path, num_samples=16):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Could not read frame count for: {video_path}")

    segment_boundaries = np.linspace(0, total_frames, num_samples + 1, dtype=int)
    sampled_frame_indices = []

    for segment_idx in range(num_samples):
        start = segment_boundaries[segment_idx]
        end = segment_boundaries[segment_idx + 1]

        if end <= start:
            frame_idx = min(start, total_frames - 1)
        else:
            frame_idx = (start + end - 1) // 2

        sampled_frame_indices.append(frame_idx)

    sampled_frames = []

    for frame_idx in sampled_frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()

        if success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            sampled_frames.append((frame_idx, frame))

    cap.release()
    return sampled_frames


sampled_frames = uniform_temporal_sampling(selected_video_path, num_samples=16)
print("Uniformly sampled frame indices:", [frame_idx for frame_idx, _ in sampled_frames])


def plot_sampled_frames(frames, columns=4):
    rows = int(np.ceil(len(frames) / columns))
    plt.figure(figsize=(4 * columns, 3 * rows))

    for plot_idx, (frame_idx, frame) in enumerate(frames, start=1):
        plt.subplot(rows, columns, plot_idx)
        plt.imshow(frame)
        plt.title(f"Frame {frame_idx}")
        plt.axis("off")

    plt.suptitle("Uniform Temporal Sampling", fontsize=16)
    plt.tight_layout()
    plt.show()


plot_sampled_frames(sampled_frames, columns=4)



# Step 2: Load pretrained ResNet18 model and modify it for UCF101.
import torchvision.models as models

num_classes = 101
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)
model.eval()

print("Model loaded: ResNet18")
print("Number of output classes:", num_classes)
print("Using device:", device)


# Step 3: Convert sampled RGB frames to a normalized PyTorch tensor.
frame_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def frames_to_tensor(frames, device):
    rgb_frames = []

    for item in frames:
        if isinstance(item, tuple):
            rgb_frames.append(item[1])
        else:
            rgb_frames.append(item)

    frame_tensors = [frame_transform(frame) for frame in rgb_frames]
    video_tensor = torch.stack(frame_tensors, dim=0)
    return video_tensor.to(device)


input_tensor = frames_to_tensor(sampled_frames, device)
print("Input tensor shape:", input_tensor.shape)


# Step 4: Run baseline prediction on sampled frames.
def predict_frames(model, frames_tensor):
    model.eval()

    with torch.no_grad():
        logits = model(frames_tensor)
        probabilities = F.softmax(logits, dim=1)
        predicted_class_indices = torch.argmax(probabilities, dim=1)

    return predicted_class_indices, probabilities


predicted_class_indices, probabilities = predict_frames(model, input_tensor)

print("Predicted class indices for sampled frames:")
print(predicted_class_indices.cpu().numpy())
print("Prediction probabilities shape:", probabilities.shape)

def aggregate_predictions(probabilities):
    # probabilities shape: (N, num_classes)
    avg_probs = probabilities.mean(dim=0)  # average over frames
    final_class = torch.argmax(avg_probs).item()
    confidence = avg_probs[final_class].item()
    return final_class, confidence

video_class, video_conf = aggregate_predictions(probabilities)

print("Final video prediction:", video_class)
print("Confidence:", video_conf)

# complete code till Pass through model step


# Step 5: Grad-CAM heatmap generation for ResNet18.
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

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        frames_tensor = frames_tensor.detach().clone().to(device)
        frames_tensor.requires_grad_(True)

        model.zero_grad()
        logits = model(frames_tensor)

        if target_class_indices is None:
            target_class_indices = torch.argmax(logits, dim=1)
        else:
            target_class_indices = target_class_indices.to(device)

        target_scores = logits.gather(1, target_class_indices.view(-1, 1)).sum()
        target_scores.backward()

        feature_maps = activations[0]
        gradient_maps = gradients[0]

        weights = gradient_maps.mean(dim=(2, 3), keepdim=True)
        cams = torch.sum(weights * feature_maps, dim=1)
        cams = F.relu(cams)

        resized_heatmaps = F.interpolate(
            cams.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        min_values = resized_heatmaps.view(resized_heatmaps.size(0), -1).min(dim=1)[0]
        max_values = resized_heatmaps.view(resized_heatmaps.size(0), -1).max(dim=1)[0]

        min_values = min_values.view(-1, 1, 1)
        max_values = max_values.view(-1, 1, 1)
        normalized_heatmaps = (resized_heatmaps - min_values) / (max_values - min_values + 1e-8)

    finally:
        forward_handle.remove()
        backward_handle.remove()

    return normalized_heatmaps.detach()


gradcam_heatmaps = compute_gradcam(
    model,
    input_tensor,
    target_class_indices=predicted_class_indices,
)

print("Grad-CAM heatmaps shape:", gradcam_heatmaps.shape)


# Step 6: Mask important and non-important regions using Grad-CAM heatmaps.
def apply_cam_masks(frames_tensor, heatmaps, threshold=0.5):
    heatmaps = heatmaps.to(frames_tensor.device)
    important_mask = (heatmaps >= threshold).float().unsqueeze(1)
    non_important_mask = 1.0 - important_mask

    important_region_frames = frames_tensor * important_mask
    non_important_region_frames = frames_tensor * non_important_mask

    return important_region_frames, non_important_region_frames


important_region_frames, non_important_region_frames = apply_cam_masks(
    input_tensor,
    gradcam_heatmaps,
    threshold=0.5,
)

print("Important-region masked tensor shape:", important_region_frames.shape)
print("Non-important-region masked tensor shape:", non_important_region_frames.shape)

def visualize_cam_and_masks(frames_tensor, heatmaps, important_frames, non_important_frames, num_display=6):
    frames_tensor = frames_tensor.detach().cpu()
    heatmaps = heatmaps.detach().cpu()
    important_frames = important_frames.detach().cpu()
    non_important_frames = non_important_frames.detach().cpu()

    def denormalize(frame_tensor):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (frame_tensor * std + mean).clamp(0, 1)

    num_frames = min(num_display, frames_tensor.shape[0])

    plt.figure(figsize=(18, 10))

    for i in range(num_frames):
        # Original
        orig = denormalize(frames_tensor[i]).permute(1, 2, 0).numpy()

        # Heatmap
        heatmap = heatmaps[i].numpy()
        heatmap_color = cm.jet(heatmap)[:, :, :3]

        overlay = 0.5 * orig + 0.5 * heatmap_color
        overlay = overlay / overlay.max()

        # Important
        imp = denormalize(important_frames[i]).permute(1, 2, 0).numpy()

        # Non-important
        non_imp = denormalize(non_important_frames[i]).permute(1, 2, 0).numpy()

        # Row 1: Original
        plt.subplot(4, num_frames, i + 1)
        plt.imshow(orig)
        plt.title(f"Orig {i}")
        plt.axis("off")

        # Row 2: CAM
        plt.subplot(4, num_frames, i + 1 + num_frames)
        plt.imshow(overlay)
        plt.title("CAM")
        plt.axis("off")

        # Row 3: Important regions kept
        plt.subplot(4, num_frames, i + 1 + 2 * num_frames)
        plt.imshow(imp)
        plt.title("Important")
        plt.axis("off")

        # Row 4: Non-important regions
        plt.subplot(4, num_frames, i + 1 + 3 * num_frames)
        plt.imshow(non_imp)
        plt.title("Non-Important")
        plt.axis("off")

    plt.suptitle("CAM and Masking Visualization", fontsize=16)
    plt.tight_layout()
    plt.show()

visualize_cam_and_masks(
    input_tensor,
    gradcam_heatmaps,
    important_region_frames,
    non_important_region_frames,
    num_display=6
)

# complete code till Masking

# Don't change the code above this


# Step 7: FGSM attack.
def normalize_imagenet_tensor(images):
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std


def denormalize_imagenet_tensor(images):
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def fgsm_attack(model, images, labels, epsilon):
    model.eval()

    images = images.detach().clone().to(device)
    labels = labels.detach().clone().to(device)
    images.requires_grad_(True)

    normalized_images = normalize_imagenet_tensor(images)
    outputs = model(normalized_images)
    loss = F.cross_entropy(outputs, labels)

    model.zero_grad()
    loss.backward()

    adversarial_images = images + epsilon * images.grad.sign()
    adversarial_images = torch.clamp(adversarial_images, 0, 1)

    return adversarial_images.detach()


epsilon = 0.03
clean_images = denormalize_imagenet_tensor(input_tensor)
fgsm_labels = predicted_class_indices

adversarial_images = fgsm_attack(
    model,
    clean_images,
    fgsm_labels,
    epsilon,
)

adversarial_input_tensor = normalize_imagenet_tensor(adversarial_images)

print("Adversarial images shape:", adversarial_images.shape)
print("Adversarial images min:", adversarial_images.min().item())
print("Adversarial images max:", adversarial_images.max().item())

adv_predicted_class_indices, adv_probabilities = predict_frames(
    model, adversarial_input_tensor
)

print("\n===== Prediction Comparison =====")
print("Original predictions:", predicted_class_indices.cpu().numpy())
print("Adversarial predictions:", adv_predicted_class_indices.cpu().numpy())

success_mask = (adv_predicted_class_indices != predicted_class_indices).float()
attack_success_rate = success_mask.mean().item()

print("\n===== Attack Evaluation =====")
print(f"Frame-level Attack Success Rate: {attack_success_rate:.4f}")

orig_conf = probabilities.max(dim=1)[0]
adv_conf = adv_probabilities.max(dim=1)[0]

confidence_drop = (orig_conf - adv_conf).mean().item()

print(f"Average Confidence (Original): {orig_conf.mean().item():.4f}")
print(f"Average Confidence (Adversarial): {adv_conf.mean().item():.4f}")
print(f"Average Confidence Drop: {confidence_drop:.4f}")

def aggregate_predictions(probabilities):
    avg_probs = probabilities.mean(dim=0)
    final_class = torch.argmax(avg_probs).item()
    confidence = avg_probs[final_class].item()
    return final_class, confidence

orig_video_class, orig_video_conf = aggregate_predictions(probabilities)
adv_video_class, adv_video_conf = aggregate_predictions(adv_probabilities)

print("\n===== Video-Level Prediction =====")
print(f"Original Video Prediction: {orig_video_class} | Confidence: {orig_video_conf:.4f}")
print(f"Adversarial Video Prediction: {adv_video_class} | Confidence: {adv_video_conf:.4f}")
print(f"Prediction Changed: {orig_video_class != adv_video_class}")

def visualize_fgsm_attack(clean_images, adversarial_images, num_display=6):
    clean_images = clean_images.detach().cpu()
    adversarial_images = adversarial_images.detach().cpu()
    perturbations = (adversarial_images - clean_images).abs()

    num_frames = min(num_display, clean_images.shape[0])
    plt.figure(figsize=(18, 8))

    for i in range(num_frames):
        clean_frame = clean_images[i].permute(1, 2, 0).numpy()
        adversarial_frame = adversarial_images[i].permute(1, 2, 0).numpy()
        perturbation = perturbations[i].mean(dim=0).numpy()

        plt.subplot(3, num_frames, i + 1)
        plt.imshow(clean_frame)
        plt.title(f"Clean {i}")
        plt.axis("off")

        plt.subplot(3, num_frames, i + 1 + num_frames)
        plt.imshow(adversarial_frame)
        plt.title("FGSM")
        plt.axis("off")

        plt.subplot(3, num_frames, i + 1 + 2 * num_frames)
        plt.imshow(perturbation, cmap="hot")
        plt.title("Difference")
        plt.axis("off")

    plt.suptitle(f"FGSM Attack Visualization, epsilon={epsilon}", fontsize=16)
    plt.tight_layout()
    plt.show()


visualize_fgsm_attack(clean_images, adversarial_images, num_display=6)

# complete code till FGSM Attack

# Don't change the code above this


# Step 8: Evaluate video-level predictions across original, adversarial, masked, and masked-adversarial frames.
def evaluate_prediction_case(case_name, model, frames_tensor, original_class, original_confidence):
    _, case_probabilities = predict_frames(model, frames_tensor)
    case_class, case_confidence = aggregate_predictions(case_probabilities)

    prediction_changed = case_class != original_class
    confidence_drop = original_confidence - case_confidence

    print(f"\n{case_name}")
    print(f"Video-level predicted class: {case_class}")
    print(f"Confidence score: {case_confidence:.4f}")
    print(f"Prediction changed compared to original: {prediction_changed}")
    print(f"Confidence drop compared to original: {confidence_drop:.4f}")

    return {
        "case_name": case_name,
        "class": case_class,
        "confidence": case_confidence,
        "prediction_changed": prediction_changed,
        "confidence_drop": confidence_drop,
    }


def compare_video_prediction_cases(model):
    original_frame_predictions, original_probabilities = predict_frames(model, input_tensor)
    original_class, original_confidence = aggregate_predictions(original_probabilities)

    imp_preds, _ = predict_frames(model, important_region_frames)

    important_clean_images = denormalize_imagenet_tensor(important_region_frames)
    important_adv_images = fgsm_attack(
        model,
        important_clean_images,
        imp_preds,
        epsilon,
    )
    important_adversarial_frames = normalize_imagenet_tensor(important_adv_images)

    print("\n===== Final Video Classification Evaluation =====")
    print("\nOriginal Reference")
    print(f"Video-level predicted class: {original_class}")
    print(f"Confidence score: {original_confidence:.4f}")

    results = []
    results.append(
        evaluate_prediction_case(
            "1. Original frames",
            model,
            input_tensor,
            original_class,
            original_confidence,
        )
    )
    results.append(
        evaluate_prediction_case(
            "2. Adversarial frames",
            model,
            adversarial_input_tensor,
            original_class,
            original_confidence,
        )
    )
    results.append(
        evaluate_prediction_case(
            "3. Important-region masked frames",
            model,
            important_region_frames,
            original_class,
            original_confidence,
        )
    )
    results.append(
        evaluate_prediction_case(
            "4. Important-region masked + adversarial frames",
            model,
            important_adversarial_frames,
            original_class,
            original_confidence,
        )
    )

    return results


evaluation_results = compare_video_prediction_cases(model)

case_names = [r["case_name"] for r in evaluation_results]
confidences = [r["confidence"] for r in evaluation_results]

plt.figure(figsize=(8,5))
plt.bar(range(len(case_names)), confidences)
plt.xticks(range(len(case_names)), case_names, rotation=30)
plt.ylabel("Confidence")
plt.title("Confidence Comparison Across Different Cases")
plt.tight_layout()
plt.show()

confidence_drops = [r["confidence_drop"] for r in evaluation_results]

plt.figure(figsize=(8,5))
plt.bar(range(len(case_names)), confidence_drops)
plt.xticks(range(len(case_names)), case_names, rotation=30)
plt.ylabel("Confidence Drop")
plt.title("Confidence Drop Comparison")
plt.tight_layout()
plt.show()

# complete code till video evaluation

# Don't change the code above this


# Final single-video evaluation: adversarial attack + CAM masking.
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def evaluate_case_metrics(case_name, frames_tensor, original_class, original_confidence):
    _, case_probabilities = predict_frames(model, frames_tensor)
    predicted_class, confidence = aggregate_predictions(case_probabilities)

    confidence_drop = original_confidence - confidence
    prediction_changed = predicted_class != original_class

    return {
        "case": case_name,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "confidence_drop": confidence_drop,
        "prediction_changed": prediction_changed,
    }


def compute_video_psnr_ssim(original_images, adversarial_images):
    original_np = original_images.detach().cpu().permute(0, 2, 3, 1).numpy()
    adversarial_np = adversarial_images.detach().cpu().permute(0, 2, 3, 1).numpy()

    psnr_values = []
    ssim_values = []

    for original_frame, adversarial_frame in zip(original_np, adversarial_np):
        psnr = peak_signal_noise_ratio(
            original_frame,
            adversarial_frame,
            data_range=1.0,
        )
        ssim = structural_similarity(
            original_frame,
            adversarial_frame,
            channel_axis=-1,
            data_range=1.0,
        )

        psnr_values.append(psnr)
        ssim_values.append(ssim)

    return {
        "average_psnr": float(np.mean(psnr_values)),
        "average_ssim": float(np.mean(ssim_values)),
        "frame_psnr": [float(value) for value in psnr_values],
        "frame_ssim": [float(value) for value in ssim_values],
    }


def plot_final_evaluation(results):
    case_names = list(results["cases"].keys())
    confidences = [results["cases"][case]["confidence"] for case in case_names]
    confidence_drops = [results["cases"][case]["confidence_drop"] for case in case_names]
    prediction_changes = [
        int(results["cases"][case]["prediction_changed"]) for case in case_names
    ]

    plt.figure(figsize=(10, 5))
    plt.bar(case_names, confidences)
    plt.ylabel("Confidence")
    plt.title("Confidence vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.bar(case_names, confidence_drops)
    plt.ylabel("Confidence Drop")
    plt.title("Confidence Drop vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.bar(case_names, prediction_changes)
    plt.ylabel("Prediction Changed")
    plt.yticks([0, 1], ["No", "Yes"])
    plt.title("Prediction Change vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.show()


def run_final_single_video_evaluation():
    original_frame_predictions, original_probabilities = predict_frames(model, input_tensor)
    original_class, original_confidence = aggregate_predictions(original_probabilities)

    important_frame_predictions, _ = predict_frames(model, important_region_frames)
    important_images = denormalize_imagenet_tensor(important_region_frames)
    important_adversarial_images = fgsm_attack(
        model,
        important_images,
        important_frame_predictions,
        epsilon,
    )
    important_adversarial_frames = normalize_imagenet_tensor(important_adversarial_images)

    case_tensors = {
        "Original": input_tensor,
        "Adversarial": adversarial_input_tensor,
        "Important masked": important_region_frames,
        "Important masked + adversarial": important_adversarial_frames,
    }

    results = {
        "original_reference": {
            "predicted_class": original_class,
            "confidence": original_confidence,
        },
        "cases": {},
        "perceptual_metrics": compute_video_psnr_ssim(
            denormalize_imagenet_tensor(input_tensor),
            denormalize_imagenet_tensor(adversarial_input_tensor),
        ),
    }

    for case_name, frames_tensor in case_tensors.items():
        results["cases"][case_name] = evaluate_case_metrics(
            case_name,
            frames_tensor,
            original_class,
            original_confidence,
        )

    print("\n===== Final Single-Video Evaluation =====")
    print(f"Original reference class: {original_class}")
    print(f"Original reference confidence: {original_confidence:.4f}")

    for case_name, case_result in results["cases"].items():
        print(f"\n{case_name}")
        print(f"Video-level predicted class: {case_result['predicted_class']}")
        print(f"Confidence: {case_result['confidence']:.4f}")
        print(f"Confidence drop: {case_result['confidence_drop']:.4f}")
        print(f"Prediction changed: {case_result['prediction_changed']}")

    print("\n===== Perceptual Metrics: Original vs Adversarial =====")
    print(f"Average PSNR: {results['perceptual_metrics']['average_psnr']:.4f}")
    print(f"Average SSIM: {results['perceptual_metrics']['average_ssim']:.4f}")

    plot_final_evaluation(results)

    return results


final_evaluation_results = run_final_single_video_evaluation()


# ====================================================
# COMPLETE UCF101 TRAINING + ADVERSARIAL ROBUSTNESS PIPELINE
# New full-pipeline code. Existing single-video code above is unchanged.
# ====================================================
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# -------------------------------
# Full pipeline configuration
# -------------------------------
FULL_PIPELINE_CONFIG = {
    "dataset_path": dataset_path, 
    "num_frames_per_video": 12,
    "batch_size": 32,
    "num_epochs": 5,
    "learning_rate": 1e-3,
    "validation_ratio": 0.2,
    "epsilon": 0.03,
    "cam_threshold": 0.5,
    "num_workers": 2,
    "max_videos_per_class": None,
    # Changed from /content/drive/... to /kaggle/working/...
    "model_save_path": "/kaggle/working/best_resnet18_ucf101.pth",
    "plot_dir": "/kaggle/working/pipeline_plots",
}

# This will now safely create the folder in Kaggle's working directory
os.makedirs(FULL_PIPELINE_CONFIG["plot_dir"], exist_ok=True)
FULL_PIPELINE_CONFIG.setdefault("show_progress", True)

try:
    from tqdm.auto import tqdm
except ImportError:
    class SimpleProgress:
        def __init__(self, iterable=None, *args, **kwargs):
            self.iterable = iterable if iterable is not None else []

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, *args, **kwargs):
            pass

    def tqdm(iterable=None, *args, **kwargs):
        return SimpleProgress(iterable, *args, **kwargs)


# -------------------------------
# Dataset preparation
# -------------------------------
full_frame_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def get_video_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count


def uniform_sample_indices(total_frames, num_samples):
    if total_frames <= 0:
        return []

    if total_frames >= num_samples:
        step = total_frames / num_samples
        return [min(int(i * step), total_frames - 1) for i in range(num_samples)]

    return [min(idx, total_frames - 1) for idx in np.linspace(0, total_frames - 1, num_samples, dtype=int)]


def discover_ucf101_videos(root_dir, extensions=(".avi", ".mp4", ".mov", ".mkv"), max_videos_per_class=None):
    class_names = sorted([
        name for name in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, name))
    ])
    class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
    video_records = []

    class_progress = tqdm(
        class_names,
        desc="Discovering class folders",
        unit="class",
        leave=False,
        disable=not FULL_PIPELINE_CONFIG.get("show_progress", True),
    )

    for class_name in class_progress:
        class_dir = os.path.join(root_dir, class_name)
        class_videos = sorted([
            os.path.join(class_dir, file_name)
            for file_name in os.listdir(class_dir)
            if file_name.lower().endswith(extensions)
        ])

        if max_videos_per_class is not None:
            class_videos = class_videos[:max_videos_per_class]

        for video_path in class_videos:
            video_records.append({
                "video_path": video_path,
                "label": class_to_idx[class_name],
                "class_name": class_name,
            })

    return video_records, class_names, class_to_idx


def stratified_video_split(video_records, validation_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    labels = sorted(set(record["label"] for record in video_records))
    train_records = []
    validation_records = []

    for label in labels:
        class_records = [record for record in video_records if record["label"] == label]
        indices = np.arange(len(class_records))
        rng.shuffle(indices)

        validation_count = max(1, int(len(class_records) * validation_ratio))
        validation_ids = set(indices[:validation_count])

        for idx, record in enumerate(class_records):
            if idx in validation_ids:
                validation_records.append(record)
            else:
                train_records.append(record)

    return train_records, validation_records


class UCF101FrameDataset(torch.utils.data.Dataset):
    def __init__(self, video_records, num_frames_per_video=12, transform=None, show_progress=True):
        self.video_records = video_records
        self.num_frames_per_video = num_frames_per_video
        self.transform = transform
        self.samples = []

        progress_records = tqdm(
            self.video_records,
            desc="Indexing videos",
            unit="video",
            leave=False,
            disable=not show_progress,
        )

        for record in progress_records:
            frame_count = get_video_frame_count(record["video_path"])
            frame_indices = uniform_sample_indices(frame_count, num_frames_per_video)

            for frame_idx in frame_indices:
                self.samples.append({
                    "video_path": record["video_path"],
                    "frame_idx": frame_idx,
                    "label": record["label"],
                    "class_name": record["class_name"],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        cap = cv2.VideoCapture(sample["video_path"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, sample["frame_idx"])
        success, frame = cap.read()
        cap.release()

        if not success:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            frame = self.transform(frame)

        label = torch.tensor(sample["label"], dtype=torch.long)
        return frame, label, sample["class_name"]


def build_ucf101_dataloaders(config):
    video_records, class_names, class_to_idx = discover_ucf101_videos(
        config["dataset_path"],
        max_videos_per_class=config["max_videos_per_class"],
    )
    train_records, validation_records = stratified_video_split(
        video_records,
        validation_ratio=config["validation_ratio"],
    )

    train_dataset = UCF101FrameDataset(
        train_records,
        num_frames_per_video=config["num_frames_per_video"],
        transform=full_frame_transform,
        show_progress=config.get("show_progress", True),
    )
    validation_dataset = UCF101FrameDataset(
        validation_records,
        num_frames_per_video=config["num_frames_per_video"],
        transform=full_frame_transform,
        show_progress=config.get("show_progress", True),
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
    )

    return train_loader, validation_loader, class_names, class_to_idx


# -------------------------------
# Model: ResNet18 transfer learning
# -------------------------------
def build_resnet18_ucf101(num_classes, device):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    transfer_model = models.resnet18(weights=weights)

    for param in transfer_model.parameters():
        param.requires_grad = False

    transfer_model.fc = nn.Linear(transfer_model.fc.in_features, num_classes)
    transfer_model = transfer_model.to(device)
    return transfer_model


def save_model_checkpoint(model, class_names, class_to_idx, config, best_validation_accuracy):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "config": config,
        "best_validation_accuracy": best_validation_accuracy,
    }
    torch.save(checkpoint, config["model_save_path"])


def load_model_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    loaded_model = build_resnet18_ucf101(len(checkpoint["class_names"]), device)
    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.eval()
    return loaded_model, checkpoint


# -------------------------------
# Training and validation loops
# -------------------------------
def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch_idx=None, num_epochs=None, show_progress=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    desc = "Train"
    if epoch_idx is not None and num_epochs is not None:
        desc = f"Epoch {epoch_idx}/{num_epochs} | Train"

    progress_loader = tqdm(
        dataloader,
        desc=desc,
        unit="batch",
        leave=False,
        disable=not show_progress,
    )

    for frames, labels, _ in progress_loader:
        frames = frames.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(frames)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * frames.size(0)
        predictions = torch.argmax(outputs, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress_loader.set_postfix({
            "loss": f"{running_loss / total:.4f}",
            "acc": f"{correct / total:.4f}",
        })

    return running_loss / total, correct / total


def validate_one_epoch(model, dataloader, criterion, device, epoch_idx=None, num_epochs=None, show_progress=True):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    desc = "Validation"
    if epoch_idx is not None and num_epochs is not None:
        desc = f"Epoch {epoch_idx}/{num_epochs} | Validation"

    progress_loader = tqdm(
        dataloader,
        desc=desc,
        unit="batch",
        leave=False,
        disable=not show_progress,
    )

    with torch.no_grad():
        for frames, labels, _ in progress_loader:
            frames = frames.to(device)
            labels = labels.to(device)

            outputs = model(frames)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * frames.size(0)
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            progress_loader.set_postfix({
                "loss": f"{running_loss / total:.4f}",
                "acc": f"{correct / total:.4f}",
            })

    return running_loss / total, correct / total


def train_resnet18_ucf101(train_loader, validation_loader, class_names, class_to_idx, config, device):
    training_model = build_resnet18_ucf101(len(class_names), device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(training_model.fc.parameters(), lr=config["learning_rate"])

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }
    best_validation_accuracy = 0.0

    for epoch in range(config["num_epochs"]):
        print(f"\nStarting epoch {epoch + 1}/{config['num_epochs']}")
        train_loss, train_accuracy = train_one_epoch(
            training_model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch_idx=epoch + 1,
            num_epochs=config["num_epochs"],
            show_progress=config.get("show_progress", True),
        )
        validation_loss, validation_accuracy = validate_one_epoch(
            training_model,
            validation_loader,
            criterion,
            device,
            epoch_idx=epoch + 1,
            num_epochs=config["num_epochs"],
            show_progress=config.get("show_progress", True),
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)

        print(
            f"Epoch [{epoch + 1}/{config['num_epochs']}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {validation_loss:.4f} | Val Acc: {validation_accuracy:.4f}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            save_model_checkpoint(
                training_model,
                class_names,
                class_to_idx,
                config,
                best_validation_accuracy,
            )
            print(f"Best model saved with validation accuracy: {best_validation_accuracy:.4f}")

    return training_model, history


# -------------------------------
# Inference utilities
# -------------------------------
def load_sampled_video_tensor(video_path, num_frames, device):
    frame_pairs = uniform_temporal_sampling(video_path, num_samples=num_frames)
    frame_tensor = frames_to_tensor(frame_pairs, device)
    return frame_pairs, frame_tensor


def infer_single_video(model, video_path, class_names, num_frames, device):
    sampled_frame_pairs, video_tensor = load_sampled_video_tensor(video_path, num_frames, device)
    frame_predictions, frame_probabilities = predict_frames(model, video_tensor)
    video_class_idx, confidence = aggregate_predictions(frame_probabilities)

    return {
        "sampled_frame_pairs": sampled_frame_pairs,
        "video_tensor": video_tensor,
        "frame_predictions": frame_predictions,
        "frame_probabilities": frame_probabilities,
        "predicted_class_idx": video_class_idx,
        "predicted_class_name": class_names[video_class_idx],
        "confidence": confidence,
    }


# -------------------------------
# Visualization helpers
# -------------------------------
def tensor_to_display_images(normalized_tensor):
    return denormalize_imagenet_tensor(normalized_tensor).detach().cpu()


def save_current_plot(plot_dir, file_name):
    output_path = os.path.join(plot_dir, file_name)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print("Saved plot:", output_path)


def plot_training_history(history, plot_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], marker="o", label="Train Accuracy")
    plt.plot(epochs, history["validation_accuracy"], marker="o", label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_current_plot(plot_dir, "accuracy_curves.png")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["validation_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_current_plot(plot_dir, "loss_curves.png")
    plt.show()


def plot_gradcam_overlay(frames_tensor, heatmaps, plot_dir, num_display=6):
    display_images = tensor_to_display_images(frames_tensor)
    heatmaps = heatmaps.detach().cpu()
    num_frames = min(num_display, display_images.shape[0])

    plt.figure(figsize=(18, 6))
    for idx in range(num_frames):
        original = display_images[idx].permute(1, 2, 0).numpy()
        heatmap = heatmaps[idx].numpy()
        heatmap_color = cm.jet(heatmap)[:, :, :3]
        overlay = np.clip(0.55 * original + 0.45 * heatmap_color, 0, 1)

        plt.subplot(2, num_frames, idx + 1)
        plt.imshow(original)
        plt.title(f"Frame {idx}")
        plt.axis("off")

        plt.subplot(2, num_frames, idx + 1 + num_frames)
        plt.imshow(overlay)
        plt.title("Grad-CAM")
        plt.axis("off")

    plt.suptitle("Grad-CAM Visualization", fontsize=16)
    plt.tight_layout()
    save_current_plot(plot_dir, "gradcam_overlay.png")
    plt.show()


def plot_cam_masks_full(frames_tensor, heatmaps, important_frames, non_important_frames, plot_dir, num_display=6):
    display_images = tensor_to_display_images(frames_tensor)
    important_images = tensor_to_display_images(important_frames)
    non_important_images = tensor_to_display_images(non_important_frames)
    heatmaps = heatmaps.detach().cpu()
    num_frames = min(num_display, display_images.shape[0])

    plt.figure(figsize=(18, 10))
    for idx in range(num_frames):
        original = display_images[idx].permute(1, 2, 0).numpy()
        heatmap_color = cm.jet(heatmaps[idx].numpy())[:, :, :3]
        overlay = np.clip(0.55 * original + 0.45 * heatmap_color, 0, 1)
        important = important_images[idx].permute(1, 2, 0).numpy()
        non_important = non_important_images[idx].permute(1, 2, 0).numpy()

        for row, image, title in [
            (0, original, "Original"),
            (1, overlay, "CAM Overlay"),
            (2, important, "Important"),
            (3, non_important, "Non-Important"),
        ]:
            plt.subplot(4, num_frames, idx + 1 + row * num_frames)
            plt.imshow(image)
            plt.title(title)
            plt.axis("off")

    plt.suptitle("CAM-Guided Masking", fontsize=16)
    plt.tight_layout()
    save_current_plot(plot_dir, "cam_guided_masking.png")
    plt.show()


def plot_fgsm_full(clean_images, adversarial_images, plot_dir, epsilon, num_display=6):
    clean_images = clean_images.detach().cpu()
    adversarial_images = adversarial_images.detach().cpu()
    perturbations = (adversarial_images - clean_images).abs()
    num_frames = min(num_display, clean_images.shape[0])

    plt.figure(figsize=(18, 8))
    for idx in range(num_frames):
        clean = clean_images[idx].permute(1, 2, 0).numpy()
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

    plt.suptitle(f"FGSM Attack, epsilon={epsilon}", fontsize=16)
    plt.tight_layout()
    save_current_plot(plot_dir, "fgsm_attack.png")
    plt.show()


def plot_final_metrics(results, perceptual_metrics, plot_dir):
    case_names = list(results.keys())
    confidences = [results[name]["confidence"] for name in case_names]
    confidence_drops = [results[name]["confidence_drop"] for name in case_names]
    prediction_changes = [int(results[name]["prediction_changed"]) for name in case_names]

    plt.figure(figsize=(9, 5))
    plt.bar(case_names, confidences)
    plt.ylabel("Confidence")
    plt.title("Confidence vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    save_current_plot(plot_dir, "confidence_vs_cases.png")
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.bar(case_names, confidence_drops)
    plt.ylabel("Confidence Drop")
    plt.title("Confidence Drop vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    save_current_plot(plot_dir, "confidence_drop_vs_cases.png")
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.bar(case_names, prediction_changes)
    plt.ylabel("Prediction Changed")
    plt.yticks([0, 1], ["False", "True"])
    plt.title("Prediction Change vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    save_current_plot(plot_dir, "prediction_change_vs_cases.png")
    plt.show()

    plt.figure(figsize=(6, 5))
    plt.bar(["Average PSNR", "Average SSIM"], [
        perceptual_metrics["average_psnr"],
        perceptual_metrics["average_ssim"],
    ])
    plt.title("Average PSNR / SSIM")
    plt.tight_layout()
    save_current_plot(plot_dir, "average_psnr_ssim.png")
    plt.show()

    frame_ids = range(len(perceptual_metrics["frame_psnr"]))
    plt.figure(figsize=(10, 5))
    plt.plot(frame_ids, perceptual_metrics["frame_psnr"], marker="o", label="PSNR")
    plt.plot(frame_ids, perceptual_metrics["frame_ssim"], marker="o", label="SSIM")
    plt.xlabel("Frame Index")
    plt.title("Frame-wise PSNR / SSIM")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_current_plot(plot_dir, "framewise_psnr_ssim.png")
    plt.show()


# -------------------------------
# Adversarial and perceptual evaluation
# -------------------------------
def compute_perceptual_metrics(original_images, adversarial_images):
    original_np = original_images.detach().cpu().permute(0, 2, 3, 1).numpy()
    adversarial_np = adversarial_images.detach().cpu().permute(0, 2, 3, 1).numpy()
    frame_psnr = []
    frame_ssim = []

    for original_frame, adversarial_frame in zip(original_np, adversarial_np):
        frame_psnr.append(float(peak_signal_noise_ratio(original_frame, adversarial_frame, data_range=1.0)))
        frame_ssim.append(float(structural_similarity(
            original_frame,
            adversarial_frame,
            channel_axis=-1,
            data_range=1.0,
        )))

    return {
        "frame_psnr": frame_psnr,
        "frame_ssim": frame_ssim,
        "average_psnr": float(np.mean(frame_psnr)),
        "average_ssim": float(np.mean(frame_ssim)),
    }


def evaluate_video_cases(model, case_tensors):
    _, original_probabilities = predict_frames(model, case_tensors["Original"])
    original_class, original_confidence = aggregate_predictions(original_probabilities)
    results = {}

    for case_name, frames_tensor in case_tensors.items():
        _, probabilities = predict_frames(model, frames_tensor)
        predicted_class, confidence = aggregate_predictions(probabilities)
        results[case_name] = {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "confidence_drop": original_confidence - confidence,
            "prediction_changed": predicted_class != original_class,
        }

    return results


def build_results_table(results, class_names):
    rows = []

    for case_name, values in results.items():
        predicted_class_idx = values["predicted_class"]
        rows.append({
            "case": case_name,
            "predicted_class": predicted_class_idx,
            "predicted_class_name": class_names[predicted_class_idx],
            "confidence": values["confidence"],
            "confidence_drop": values["confidence_drop"],
            "prediction_changed": values["prediction_changed"],
        })

    return pd.DataFrame(rows)


# -------------------------------
# End-to-end full pipeline runner
# -------------------------------
def run_complete_ucf101_pipeline(config=FULL_PIPELINE_CONFIG, train_model=True, inference_video_path=None):
    print("\n[1/8] Building UCF101 dataloaders...")
    train_loader, validation_loader, class_names, class_to_idx = build_ucf101_dataloaders(config)
    print("Number of classes:", len(class_names))
    print("Train frame samples:", len(train_loader.dataset))
    print("Validation frame samples:", len(validation_loader.dataset))

    if train_model:
        print("\n[2/8] Training ResNet18 classifier...")
        trained_model, history = train_resnet18_ucf101(
            train_loader,
            validation_loader,
            class_names,
            class_to_idx,
            config,
            device,
        )
    else:
        print("\n[2/8] Loading saved ResNet18 classifier...")
        trained_model, checkpoint = load_model_checkpoint(config["model_save_path"], device)
        history = checkpoint.get("history", {
            "train_loss": [],
            "train_accuracy": [],
            "validation_loss": [],
            "validation_accuracy": [],
        })

    if len(history["train_loss"]) > 0:
        print("\n[3/8] Plotting training history...")
        plot_training_history(history, config["plot_dir"])

    if inference_video_path is None:
        inference_video_path = validation_loader.dataset.video_records[0]["video_path"]

    print("\n[4/8] Running single-video inference...")
    inference_output = infer_single_video(
        trained_model,
        inference_video_path,
        class_names,
        config["num_frames_per_video"],
        device,
    )

    video_tensor = inference_output["video_tensor"]
    frame_predictions = inference_output["frame_predictions"]
    clean_images = denormalize_imagenet_tensor(video_tensor)

    print("\n[5/8] Generating Grad-CAM heatmaps and CAM masks...")
    cam_heatmaps = compute_gradcam(
        trained_model,
        video_tensor,
        target_class_indices=frame_predictions,
    )
    important_frames, non_important_frames = apply_cam_masks(
        video_tensor,
        cam_heatmaps,
        threshold=config["cam_threshold"],
    )

    print("\n[6/8] Running FGSM attacks...")
    adversarial_images = fgsm_attack(
        trained_model,
        clean_images,
        frame_predictions,
        config["epsilon"],
    )
    adversarial_frames = normalize_imagenet_tensor(adversarial_images)

    important_predictions, _ = predict_frames(trained_model, important_frames)
    important_images = denormalize_imagenet_tensor(important_frames)
    important_adversarial_images = fgsm_attack(
        trained_model,
        important_images,
        important_predictions,
        config["epsilon"],
    )
    important_adversarial_frames = normalize_imagenet_tensor(important_adversarial_images)

    print("\n[7/8] Computing robustness and perceptual metrics...")
    case_tensors = {
        "Original": video_tensor,
        "Adversarial": adversarial_frames,
        "Important masked": important_frames,
        "Important masked + adversarial": important_adversarial_frames,
    }
    results = evaluate_video_cases(trained_model, case_tensors)
    perceptual_metrics = compute_perceptual_metrics(clean_images, adversarial_images)
    results_table = build_results_table(results, class_names)

    print("\nSingle-video inference")
    print("Video:", inference_video_path)
    print("Predicted class:", inference_output["predicted_class_name"])
    print(f"Confidence: {inference_output['confidence']:.4f}")

    print("\nFinal Results Table")
    print(results_table.to_string(index=False))

    print("\nPerceptual Metrics")
    print(f"Average PSNR: {perceptual_metrics['average_psnr']:.4f}")
    print(f"Average SSIM: {perceptual_metrics['average_ssim']:.4f}")

    print("\n[8/8] Generating and saving visualizations...")
    plot_gradcam_overlay(video_tensor, cam_heatmaps, config["plot_dir"])
    plot_cam_masks_full(video_tensor, cam_heatmaps, important_frames, non_important_frames, config["plot_dir"])
    plot_fgsm_full(clean_images, adversarial_images, config["plot_dir"], config["epsilon"])
    plot_final_metrics(results, perceptual_metrics, config["plot_dir"])

    return {
        "model": trained_model,
        "history": history,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "inference_output": inference_output,
        "results": results,
        "results_table": results_table,
        "perceptual_metrics": perceptual_metrics,
    }


# Run this in Colab when you are ready for the complete dataset pipeline:
full_pipeline_outputs = run_complete_ucf101_pipeline(
    config=FULL_PIPELINE_CONFIG,
    train_model=True,
    inference_video_path=None,
)
