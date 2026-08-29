import os
import time  # <-- Added time module
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []

from model import build_resnet18_ucf101, save_model_checkpoint


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch_idx=None, num_epochs=None, show_progress=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    desc = "Train"
    if epoch_idx is not None and num_epochs is not None:
        desc = "Epoch " + str(epoch_idx) + "/" + str(num_epochs) + " | Train"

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
            "loss": "{:.4f}".format(running_loss / total),
            "acc":  "{:.4f}".format(correct / total),
        })

    return running_loss / total, correct / total


def validate_one_epoch(model, dataloader, criterion, device, epoch_idx=None, num_epochs=None, show_progress=True):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    desc = "Validation"
    if epoch_idx is not None and num_epochs is not None:
        desc = "Epoch " + str(epoch_idx) + "/" + str(num_epochs) + " | Validation"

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
                "loss": "{:.4f}".format(running_loss / total),
                "acc":  "{:.4f}".format(correct / total),
            })

    return running_loss / total, correct / total


def train_resnet18_ucf101(train_loader, validation_loader, class_names, class_to_idx, config, device):
    model = build_resnet18_ucf101(len(class_names), device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=config["learning_rate"])

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }
    best_validation_accuracy = 0.0

    # <-- Start timing the entire training process
    total_start_time = time.time() 

    for epoch in range(config["num_epochs"]):
        # <-- Start timing this specific epoch
        epoch_start_time = time.time() 
        
        print("\nStarting epoch " + str(epoch + 1) + "/" + str(config["num_epochs"]))

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch_idx=epoch + 1,
            num_epochs=config["num_epochs"],
            show_progress=config.get("show_progress", True),
        )

        validation_loss, validation_accuracy = validate_one_epoch(
            model,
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

        # <-- Calculate how long the epoch took
        epoch_duration = time.time() - epoch_start_time 
        epoch_mins = int(epoch_duration // 60)
        epoch_secs = int(epoch_duration % 60)

        # <-- Updated print statement to include time
        print(
            "Epoch [" + str(epoch + 1) + "/" + str(config["num_epochs"]) + "] "
            "Train Loss: {:.4f} | Train Acc: {:.4f} | "
            "Val Loss: {:.4f} | Val Acc: {:.4f} | "
            "Time: {}m {}s".format(
                train_loss, train_accuracy, validation_loss, validation_accuracy, epoch_mins, epoch_secs
            )
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            save_model_checkpoint(
                model,
                class_names,
                class_to_idx,
                config,
                best_validation_accuracy,
            )
            print("Best model saved with validation accuracy: {:.4f}".format(best_validation_accuracy))

    # <-- Calculate total training time after the loop finishes
    total_duration = time.time() - total_start_time 
    total_mins = int(total_duration // 60)
    total_secs = int(total_duration % 60)
    print("\nTraining completed in {}m {}s".format(total_mins, total_secs)) 

    return model, history


def plot_training_history(history, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], marker="o", label="Train Accuracy")
    plt.plot(epochs, history["validation_accuracy"], marker="o", label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "accuracy_curves.png"), dpi=200, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["validation_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "loss_curves.png"), dpi=200, bbox_inches="tight")
    plt.show()