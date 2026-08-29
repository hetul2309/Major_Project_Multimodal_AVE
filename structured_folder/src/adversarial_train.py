import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []

from model import build_resnet18_ucf101, save_model_checkpoint
from dataset import denormalize_tensor, normalize_tensor


def fgsm_batch(model, frames, labels, epsilon, device):
    frames_denorm = denormalize_tensor(frames.to(device))
    frames_denorm = frames_denorm.detach().clone()
    frames_denorm.requires_grad_(True)

    normalized = normalize_tensor(frames_denorm)
    outputs    = model(normalized)
    loss       = F.cross_entropy(outputs, labels.to(device))

    model.zero_grad()
    loss.backward()

    adversarial = frames_denorm + epsilon * frames_denorm.grad.sign()
    adversarial = torch.clamp(adversarial, 0, 1)
    adversarial = normalize_tensor(adversarial.detach())

    return adversarial


def adversarial_train_one_epoch(model, dataloader, criterion, optimizer, epsilon, device, epoch_idx=None, num_epochs=None, show_progress=True):
    model.train()

    running_loss_clean = 0.0
    running_loss_adv   = 0.0
    correct_clean      = 0
    correct_adv        = 0
    total              = 0

    desc = "Adv Train"
    if epoch_idx is not None and num_epochs is not None:
        desc = "Epoch " + str(epoch_idx) + "/" + str(num_epochs) + " | Adv Train"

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

        adv_frames = fgsm_batch(model, frames, labels, epsilon, device)

        optimizer.zero_grad()

        outputs_clean = model(frames)
        loss_clean    = criterion(outputs_clean, labels)

        outputs_adv = model(adv_frames)
        loss_adv    = criterion(outputs_adv, labels)

        loss = 0.5 * loss_clean + 0.5 * loss_adv
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss_clean += loss_clean.item() * batch_size
        running_loss_adv   += loss_adv.item()   * batch_size
        correct_clean      += (torch.argmax(outputs_clean, dim=1) == labels).sum().item()
        correct_adv        += (torch.argmax(outputs_adv,   dim=1) == labels).sum().item()
        total              += batch_size

        progress_loader.set_postfix({
            "clean_loss": "{:.4f}".format(running_loss_clean / total),
            "adv_loss":   "{:.4f}".format(running_loss_adv   / total),
            "clean_acc":  "{:.4f}".format(correct_clean / total),
            "adv_acc":    "{:.4f}".format(correct_adv   / total),
        })

    return (
        running_loss_clean / total,
        running_loss_adv   / total,
        correct_clean      / total,
        correct_adv        / total,
    )


def adversarial_validate_one_epoch(model, dataloader, criterion, epsilon, device, epoch_idx=None, num_epochs=None, show_progress=True):
    model.eval()

    running_loss_clean = 0.0
    running_loss_adv   = 0.0
    correct_clean      = 0
    correct_adv        = 0
    total              = 0

    desc = "Adv Val"
    if epoch_idx is not None and num_epochs is not None:
        desc = "Epoch " + str(epoch_idx) + "/" + str(num_epochs) + " | Adv Val"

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

        adv_frames = fgsm_batch(model, frames, labels, epsilon, device)

        with torch.no_grad():
            outputs_clean = model(frames)
            loss_clean    = criterion(outputs_clean, labels)

            outputs_adv = model(adv_frames)
            loss_adv    = criterion(outputs_adv, labels)

        batch_size = labels.size(0)
        running_loss_clean += loss_clean.item() * batch_size
        running_loss_adv   += loss_adv.item()   * batch_size
        correct_clean      += (torch.argmax(outputs_clean, dim=1) == labels).sum().item()
        correct_adv        += (torch.argmax(outputs_adv,   dim=1) == labels).sum().item()
        total              += batch_size

        progress_loader.set_postfix({
            "val_clean_acc": "{:.4f}".format(correct_clean / total),
            "val_adv_acc":   "{:.4f}".format(correct_adv   / total),
        })

    return (
        running_loss_clean / total,
        running_loss_adv   / total,
        correct_clean      / total,
        correct_adv        / total,
    )


def train_adversarial_resnet18_ucf101(train_loader, validation_loader, class_names, class_to_idx, config, device):
    model     = build_resnet18_ucf101(len(class_names), device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=config["learning_rate"])
    epsilon   = config["epsilon"]

    history = {
        "train_loss_clean": [],
        "train_loss_adv":   [],
        "train_acc_clean":  [],
        "train_acc_adv":    [],
        "val_loss_clean":   [],
        "val_loss_adv":     [],
        "val_acc_clean":    [],
        "val_acc_adv":      [],
    }

    best_val_acc_adv = 0.0
    adv_save_path    = config["model_save_path"].replace(".pth", "_adversarial.pth")
    adv_config       = dict(config)
    adv_config["model_save_path"] = adv_save_path

    for epoch in range(config["num_epochs"]):
        print("\nAdversarial Training Epoch " + str(epoch + 1) + "/" + str(config["num_epochs"]))

        tl_clean, tl_adv, ta_clean, ta_adv = adversarial_train_one_epoch(
            model, train_loader, criterion, optimizer, epsilon, device,
            epoch_idx=epoch + 1, num_epochs=config["num_epochs"],
            show_progress=config.get("show_progress", True),
        )

        vl_clean, vl_adv, va_clean, va_adv = adversarial_validate_one_epoch(
            model, validation_loader, criterion, epsilon, device,
            epoch_idx=epoch + 1, num_epochs=config["num_epochs"],
            show_progress=config.get("show_progress", True),
        )

        history["train_loss_clean"].append(tl_clean)
        history["train_loss_adv"].append(tl_adv)
        history["train_acc_clean"].append(ta_clean)
        history["train_acc_adv"].append(ta_adv)
        history["val_loss_clean"].append(vl_clean)
        history["val_loss_adv"].append(vl_adv)
        history["val_acc_clean"].append(va_clean)
        history["val_acc_adv"].append(va_adv)

        print(
            "  Train | Clean Loss: {:.4f} Acc: {:.4f} | Adv Loss: {:.4f} Acc: {:.4f}".format(
                tl_clean, ta_clean, tl_adv, ta_adv
            )
        )
        print(
            "  Val   | Clean Acc: {:.4f} | Adv Acc: {:.4f}".format(va_clean, va_adv)
        )

        if va_adv > best_val_acc_adv:
            best_val_acc_adv = va_adv
            save_model_checkpoint(model, class_names, class_to_idx, adv_config, best_val_acc_adv)
            print("  Best adversarial model saved. Val Adv Acc: {:.4f}".format(best_val_acc_adv))

    return model, history


def plot_adversarial_training_history(history, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    epochs = range(1, len(history["train_acc_clean"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_acc_clean"], marker="o", label="Train Clean Acc")
    plt.plot(epochs, history["train_acc_adv"],   marker="o", label="Train Adv Acc")
    plt.plot(epochs, history["val_acc_clean"],   marker="s", label="Val Clean Acc")
    plt.plot(epochs, history["val_acc_adv"],     marker="s", label="Val Adv Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Adversarial Training: Clean vs Adversarial Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "adv_training_accuracy.png"), dpi=200, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss_clean"], marker="o", label="Train Clean Loss")
    plt.plot(epochs, history["train_loss_adv"],   marker="o", label="Train Adv Loss")
    plt.plot(epochs, history["val_loss_clean"],   marker="s", label="Val Clean Loss")
    plt.plot(epochs, history["val_loss_adv"],     marker="s", label="Val Adv Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Adversarial Training: Clean vs Adversarial Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "adv_training_loss.png"), dpi=200, bbox_inches="tight")
    plt.show()


def compare_models_side_by_side(clean_results, adv_results, clean_asr, adv_asr, clean_perceptual, adv_perceptual, class_names, plot_dir, metrics_dir):
    os.makedirs(plot_dir,    exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    case_names       = list(clean_results.keys())
    clean_confs      = [clean_results[c]["confidence"]      for c in case_names]
    adv_confs        = [adv_results[c]["confidence"]        for c in case_names]
    clean_drops      = [clean_results[c]["confidence_drop"] for c in case_names]
    adv_drops        = [adv_results[c]["confidence_drop"]   for c in case_names]

    x      = np.arange(len(case_names))
    width  = 0.35

    plt.figure(figsize=(12, 5))
    plt.bar(x - width / 2, clean_confs, width, label="Clean Model",               color="steelblue")
    plt.bar(x + width / 2, adv_confs,   width, label="Adversarially Trained Model", color="tomato")
    plt.xticks(x, case_names, rotation=20, ha="right")
    plt.ylabel("Confidence")
    plt.title("Confidence Comparison: Clean vs Adversarially Trained Model")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "compare_confidence.png"), dpi=200, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.bar(x - width / 2, clean_drops, width, label="Clean Model",               color="steelblue")
    plt.bar(x + width / 2, adv_drops,   width, label="Adversarially Trained Model", color="tomato")
    plt.xticks(x, case_names, rotation=20, ha="right")
    plt.ylabel("Confidence Drop")
    plt.title("Confidence Drop Comparison: Clean vs Adversarially Trained Model")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "compare_confidence_drop.png"), dpi=200, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(clean_asr["epsilons"], [v * 100 for v in clean_asr["asr"]], marker="o", linewidth=2, label="Clean Model",                color="steelblue")
    plt.plot(adv_asr["epsilons"],   [v * 100 for v in adv_asr["asr"]],   marker="o", linewidth=2, label="Adversarially Trained Model",  color="tomato")
    plt.fill_between(clean_asr["epsilons"], [v * 100 for v in clean_asr["asr"]], alpha=0.12, color="steelblue")
    plt.fill_between(adv_asr["epsilons"],   [v * 100 for v in adv_asr["asr"]],  alpha=0.12, color="tomato")
    plt.xlabel("Epsilon")
    plt.ylabel("Attack Success Rate (%)")
    plt.title("ASR Comparison: Clean vs Adversarially Trained Model")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "compare_asr.png"), dpi=200, bbox_inches="tight")
    plt.show()

    metrics = [
        ["Average PSNR (dB)", clean_perceptual["average_psnr"], adv_perceptual["average_psnr"]],
        ["Average SSIM",      clean_perceptual["average_ssim"], adv_perceptual["average_ssim"]],
    ]
    df_metrics = pd.DataFrame(metrics, columns=["Metric", "Clean Model", "Adversarially Trained Model"])
    print("\nPerceptual Quality Comparison:")
    print(df_metrics.to_string(index=False))

    rows = []
    for case in case_names:
        rows.append({
            "case":                         case,
            "clean_confidence":             clean_results[case]["confidence"],
            "adv_model_confidence":         adv_results[case]["confidence"],
            "clean_confidence_drop":        clean_results[case]["confidence_drop"],
            "adv_model_confidence_drop":    adv_results[case]["confidence_drop"],
            "clean_prediction_changed":     clean_results[case]["prediction_changed"],
            "adv_model_prediction_changed": adv_results[case]["prediction_changed"],
        })

    df_compare = pd.DataFrame(rows)

    asr_rows = []
    for eps, c_asr, a_asr in zip(clean_asr["epsilons"], clean_asr["asr"], adv_asr["asr"]):
        asr_rows.append({
            "epsilon":       eps,
            "clean_asr":     c_asr,
            "adv_model_asr": a_asr,
        })
    df_asr = pd.DataFrame(asr_rows)

    df_compare.to_csv(os.path.join(metrics_dir, "comparison_results.csv"),    index=False)
    df_asr.to_csv(os.path.join(metrics_dir, "comparison_asr.csv"),            index=False)
    df_metrics.to_csv(os.path.join(metrics_dir, "comparison_perceptual.csv"), index=False)

    print("Comparison CSVs saved to:", metrics_dir)
