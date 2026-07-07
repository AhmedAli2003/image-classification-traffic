"""Train ResNet50 from scratch on GTSRB with a stratified train/val split."""

import argparse
import json
import random
import time
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from common import (
    CHECKPOINT_PATH,
    CLASS_NAMES,
    MODELS_DIR,
    OUTPUTS_DIR,
    TRAIN_DIR,
    build_model,
    get_eval_transform,
    get_train_transform,
)

SEED = 42


class TransformSubset(Dataset):
    """Subset of an ImageFolder with its own transform (train vs val augmentation)."""

    def __init__(self, dataset: ImageFolder, indices: list[int], transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        path, label = self.dataset.samples[self.indices[i]]
        image = self.dataset.loader(path)
        return self.transform(image), label


def make_loaders(batch_size: int, smoke: bool):
    # ImageFolder sorts class dirs lexically ("0", "1", "10", ...); remap to int ids.
    base = ImageFolder(TRAIN_DIR)
    folder_to_class = {idx: int(name) for name, idx in base.class_to_idx.items()}
    base.samples = [(p, folder_to_class[t]) for p, t in base.samples]
    base.targets = [t for _, t in base.samples]

    indices = np.arange(len(base.samples))
    labels = np.array(base.targets)
    train_idx, val_idx = train_test_split(
        indices, test_size=0.15, stratify=labels, random_state=SEED
    )

    if smoke:
        rng = np.random.default_rng(SEED)
        train_idx = rng.choice(train_idx, size=512, replace=False)
        val_idx = rng.choice(val_idx, size=128, replace=False)

    train_ds = TransformSubset(base, list(train_idx), get_train_transform())
    val_ds = TransformSubset(base, list(val_idx), get_eval_transform())
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    loader_kwargs = dict(num_workers=4, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)

    train_labels = labels[train_idx]
    return train_loader, val_loader, train_labels


def class_weights(train_labels: np.ndarray, device: str) -> torch.Tensor:
    counts = Counter(train_labels.tolist())
    weights = torch.tensor(
        [len(train_labels) / (len(CLASS_NAMES) * counts.get(c, 1)) for c in range(len(CLASS_NAMES))],
        dtype=torch.float32,
        device=device,
    )
    return weights


def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool):
    model.train(train)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * targets.size(0)
            correct += (outputs.argmax(1) == targets).sum().item()
            seen += targets.size(0)
    return total_loss / seen, correct / seen


def plot_history(history: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="val")
    ax1.set_xlabel("epoch"), ax1.set_ylabel("loss"), ax1.set_title("Loss"), ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="val")
    ax2.set_xlabel("epoch"), ax2.set_ylabel("accuracy"), ax2.set_title("Accuracy"), ax2.legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet50 from scratch on GTSRB")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10, help="early stopping patience")
    parser.add_argument("--smoke", action="store_true", help="1 quick run on ~512 images")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    train_loader, val_loader, train_labels = make_loaders(args.batch_size, args.smoke)

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_labels, device), label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc, epochs_without_improvement = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, train=False
        )
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr)

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "val_acc": val_acc,
                    "epoch": epoch,
                    "img_size": 64,
                },
                CHECKPOINT_PATH,
            )
            marker = "  * saved"
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"lr {lr:.2e} | {time.time() - start:.1f}s{marker}",
            flush=True,
        )

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping: no val accuracy improvement in {args.patience} epochs")
            break

    with open(OUTPUTS_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history)
    print(f"Best val accuracy: {best_val_acc:.4f} — checkpoint at {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
