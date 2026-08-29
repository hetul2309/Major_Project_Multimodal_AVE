import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def predict_frames(model, frames_tensor):
    model.eval()

    with torch.no_grad():
        logits        = model(frames_tensor)
        probabilities = F.softmax(logits, dim=1)
        predicted_class_indices = torch.argmax(probabilities, dim=1)

    return predicted_class_indices, probabilities


def aggregate_predictions(probabilities):
    avg_probs    = probabilities.mean(dim=0)
    final_class  = torch.argmax(avg_probs).item()
    confidence   = avg_probs[final_class].item()
    return final_class, confidence


def evaluate_video_cases(model, case_tensors):
    _, original_probabilities = predict_frames(model, case_tensors["Original"])
    original_class, original_confidence = aggregate_predictions(original_probabilities)

    results = {}

    for case_name, frames_tensor in case_tensors.items():
        _, probabilities = predict_frames(model, frames_tensor)
        predicted_class, confidence = aggregate_predictions(probabilities)

        results[case_name] = {
            "predicted_class":    predicted_class,
            "confidence":         confidence,
            "confidence_drop":    original_confidence - confidence,
            "prediction_changed": predicted_class != original_class,
        }

    return results


def build_results_table(results, class_names):
    rows = []

    for case_name, values in results.items():
        predicted_class_idx = values["predicted_class"]
        rows.append({
            "case":                 case_name,
            "predicted_class":      predicted_class_idx,
            "predicted_class_name": class_names[predicted_class_idx],
            "confidence":           values["confidence"],
            "confidence_drop":      values["confidence_drop"],
            "prediction_changed":   values["prediction_changed"],
        })

    return pd.DataFrame(rows)


def compute_perceptual_metrics(original_images, adversarial_images):
    original_np    = original_images.detach().cpu().permute(0, 2, 3, 1).numpy()
    adversarial_np = adversarial_images.detach().cpu().permute(0, 2, 3, 1).numpy()

    frame_psnr = []
    frame_ssim = []

    for original_frame, adversarial_frame in zip(original_np, adversarial_np):
        frame_psnr.append(float(
            peak_signal_noise_ratio(original_frame, adversarial_frame, data_range=1.0)
        ))
        frame_ssim.append(float(
            structural_similarity(
                original_frame,
                adversarial_frame,
                channel_axis=-1,
                data_range=1.0,
            )
        ))

    return {
        "frame_psnr":    frame_psnr,
        "frame_ssim":    frame_ssim,
        "average_psnr":  float(np.mean(frame_psnr)),
        "average_ssim":  float(np.mean(frame_ssim)),
    }


def plot_final_metrics(results, perceptual_metrics, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)

    case_names        = list(results.keys())
    confidences       = [results[name]["confidence"]       for name in case_names]
    confidence_drops  = [results[name]["confidence_drop"]  for name in case_names]
    prediction_changes = [int(results[name]["prediction_changed"]) for name in case_names]

    plt.figure(figsize=(9, 5))
    plt.bar(case_names, confidences)
    plt.ylabel("Confidence")
    plt.title("Confidence vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "confidence_vs_cases.png"), dpi=200, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.bar(case_names, confidence_drops)
    plt.ylabel("Confidence Drop")
    plt.title("Confidence Drop vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "confidence_drop_vs_cases.png"), dpi=200, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.bar(case_names, prediction_changes)
    plt.ylabel("Prediction Changed")
    plt.yticks([0, 1], ["False", "True"])
    plt.title("Prediction Change vs Cases")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "prediction_change_vs_cases.png"), dpi=200, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(6, 5))
    plt.bar(["Average PSNR", "Average SSIM"], [
        perceptual_metrics["average_psnr"],
        perceptual_metrics["average_ssim"],
    ])
    plt.title("Average PSNR / SSIM")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "average_psnr_ssim.png"), dpi=200, bbox_inches="tight")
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
    plt.savefig(os.path.join(plot_dir, "framewise_psnr_ssim.png"), dpi=200, bbox_inches="tight")
    plt.show()


def save_results_csv(results_table, perceptual_metrics, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    results_path = os.path.join(output_dir, "robustness_results.csv")
    results_table.to_csv(results_path, index=False)
    print("Saved:", results_path)

    perceptual_path = os.path.join(output_dir, "perceptual_metrics.csv")
    pd.DataFrame([{
        "average_psnr": perceptual_metrics["average_psnr"],
        "average_ssim": perceptual_metrics["average_ssim"],
    }]).to_csv(perceptual_path, index=False)
    print("Saved:", perceptual_path)
