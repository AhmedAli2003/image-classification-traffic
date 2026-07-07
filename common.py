"""Shared constants, class names, model factory, and transforms for GTSRB."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50

IMG_SIZE = 64
NUM_CLASSES = 43
# Single mean/std keeps train / eval / app normalization identical.
NORM_MEAN = [0.5, 0.5, 0.5]
NORM_STD = [0.5, 0.5, 0.5]

DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "Train"
TEST_DIR = DATA_DIR / "Test"
TEST_CSV = DATA_DIR / "Test.csv"
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
CHECKPOINT_PATH = MODELS_DIR / "best_model.pt"

CLASS_NAMES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
}


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """ResNet50 trained from scratch — no pretrained weights (assignment requirement)."""
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# No horizontal/vertical flips: mirrored traffic signs change meaning
# (turn-left becomes turn-right, pictograms/text mirror).
def get_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomRotation(10),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )


def load_checkpoint(path: Path = CHECKPOINT_PATH, device: str = "cpu"):
    """Load a training checkpoint; returns (model in eval mode, checkpoint dict)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
