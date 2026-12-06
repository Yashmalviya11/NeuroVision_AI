"""Example training script. Adapt paths/hyper-parameters, keep MODEL_PATH the same as predict.py uses."""
import random

import numpy as np
import torch
import torch.nn as nn

from utils.dataset import get_dataloaders
from utils.model_loader import load_model
from utils.trainer import train_model

SEED = 42
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"
MODEL_PATH = "models/best_model.pth"   # <- must match the path your predict.py loads
EPOCHS = 20
BATCH_SIZE = 32
LR = 1e-4


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, val_loader, test_loader, classes, class_weights = get_dataloaders(
        TRAIN_DIR, TEST_DIR, batch_size=BATCH_SIZE
    )
    print("Classes:", classes)
    print("Class weights:", class_weights.tolist())

    model = load_model(len(classes)).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, EPOCHS, MODEL_PATH, class_names=classes,
    )
    print("Now run:  python evaluate_model.py")


if __name__ == "__main__":
    main()
