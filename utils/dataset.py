import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(image_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return train_transform, eval_transform


def compute_class_weights(targets, num_classes):
    """Inverse-frequency weights so rare classes (e.g. Moderate) count more in the loss."""
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    train_dir,
    test_dir,
    image_size=224,
    batch_size=32,
    num_workers=0,
    val_split=0.15,
    seed=42,
):
    """
    Returns: train_loader, val_loader, test_loader, class_names, class_weights

    The validation set is carved out of the training folder (stratified), so the test
    set is only used once, for the final evaluation. NOTE: this is a random split of
    images. If your dataset has several slices per patient, slices of one patient can
    land on both sides; use patient-level splitting if patient IDs are available.
    """
    train_t, eval_t = get_transforms(image_size)

    # Two views of the same folder: augmented for training, clean for validation.
    train_full = datasets.ImageFolder(train_dir, transform=train_t)
    val_full = datasets.ImageFolder(train_dir, transform=eval_t)

    targets = np.array(train_full.targets)
    indices = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_split, stratify=targets, random_state=seed
    )

    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(val_full, val_idx)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_t)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)

    class_weights = compute_class_weights(targets[train_idx], len(train_full.classes))
    return train_loader, val_loader, test_loader, train_full.classes, class_weights


def get_test_loader(test_dir, image_size=224, batch_size=32, num_workers=0):
    """Test loader only (used by evaluate_model.py). Returns loader, class_names."""
    _, eval_t = get_transforms(image_size)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_t)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return loader, test_ds.classes
