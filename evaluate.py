"""Evaluate the best checkpoint on the official GTSRB test set (Test.csv)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset

from common import (
    CHECKPOINT_PATH,
    CLASS_NAMES,
    DATA_DIR,
    OUTPUTS_DIR,
    TEST_CSV,
    get_eval_transform,
    load_checkpoint,
)


class GTSRBTestDataset(Dataset):
    """Test images with labels from Test.csv (the Test/ folder is not an ImageFolder)."""

    def __init__(self):
        df = pd.read_csv(TEST_CSV)
        self.paths = [DATA_DIR / p for p in df["Path"]]
        self.labels = df["ClassId"].tolist()
        self.transform = get_eval_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        image = Image.open(self.paths[i]).convert("RGB")
        return self.transform(image), self.labels[i]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(CHECKPOINT_PATH, device)
    print(f"Loaded checkpoint (epoch {checkpoint['epoch']}, val acc {checkpoint['val_acc']:.4f})")

    loader = DataLoader(GTSRBTestDataset(), batch_size=256, num_workers=4, pin_memory=True)
    all_preds, all_targets = [], []
    with torch.no_grad():
        for images, targets in loader:
            outputs = model(images.to(device, non_blocking=True))
            all_preds.append(outputs.argmax(1).cpu())
            all_targets.append(targets)
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_targets).numpy()

    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nTest accuracy: {accuracy:.4f} ({len(y_true)} images)\n")

    target_names = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]
    report_text = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print(report_text)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    with open(OUTPUTS_DIR / "classification_report.txt", "w") as f:
        f.write(f"Test accuracy: {accuracy:.4f}\n\n{report_text}")

    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, digits=4, output_dict=True
    )
    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump({"test_accuracy": accuracy, "report": report_dict}, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(cm, annot=False, cmap="Blues", ax=ax, square=True)
    ax.set_xlabel("Predicted class id")
    ax.set_ylabel("True class id")
    ax.set_title(f"GTSRB confusion matrix — test accuracy {accuracy:.4f}")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved report, metrics.json and confusion matrix to {OUTPUTS_DIR}/")

    # Worst classes by F1 for honest reporting.
    per_class = [(name, report_dict[name]["f1-score"]) for name in target_names]
    per_class.sort(key=lambda x: x[1])
    print("\nWorst 5 classes by F1:")
    for name, f1 in per_class[:5]:
        print(f"  {f1:.4f}  {name}")


if __name__ == "__main__":
    main()
