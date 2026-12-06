import copy
import json
import os

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def _macro(labels, preds):
    p, r, f, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return p, r, f


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    epochs,
    model_save_path,
    class_names=None,
    patience=5,
    grad_clip=1.0,
    history_path="outputs/history/training_history.json",
):
    """
    Trains with early stopping on validation MACRO-F1 (not accuracy), so a model that
    ignores the rare class cannot win just because the big classes are easy.
    """
    history = {
        "train_loss": [], "val_loss": [],
        "train_accuracy": [], "val_accuracy": [],
        "val_precision_macro": [], "val_recall_macro": [], "val_f1_macro": [],
        "lr": [],
    }

    best_state = copy.deepcopy(model.state_dict())
    best_f1 = -1.0
    best_acc = 0.0
    counter = 0

    os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(model_save_path) or ".", exist_ok=True)

    if class_names is not None:
        names_path = os.path.join(os.path.dirname(model_save_path) or ".", "class_names.json")
        with open(names_path, "w", encoding="utf-8") as f:
            json.dump(list(class_names), f)

    for epoch in range(epochs):
        print(f"\nEpoch [{epoch + 1}/{epochs}]")
        print("-" * 50)

        # ---------------- Training ----------------
        model.train()
        running_loss = 0.0
        train_preds, train_labels = [], []

        for batch_idx, (images, labels) in enumerate(train_loader):
            if batch_idx == 0 or (batch_idx + 1) % 50 == 0:
                print(f"Training batch {batch_idx + 1}/{len(train_loader)}")

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            running_loss += loss.item()
            train_preds.extend(outputs.argmax(1).cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)

        # ---------------- Validation ----------------
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                val_preds.extend(outputs.argmax(1).cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        precision, recall, f1 = _macro(val_labels, val_preds)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        history["val_precision_macro"].append(precision)
        history["val_recall_macro"].append(recall)
        history["val_f1_macro"].append(f1)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        print(f"Train loss {train_loss:.4f} | Train acc {train_acc:.4f}")
        print(f"Val loss   {val_loss:.4f} | Val acc   {val_acc:.4f}")
        print(f"Val macro: precision {precision:.4f} | recall {recall:.4f} | F1 {f1:.4f}")

        if f1 > best_f1:
            best_f1, best_acc = f1, val_acc
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, model_save_path)
            counter = 0
            print("✅ Best model saved")
        else:
            counter += 1
            print(f"No improvement ({counter}/{patience})")
            if counter >= patience:
                print("\n🛑 Early stopping triggered")
                break

    history["best_val_f1_macro"] = best_f1
    history["best_validation_accuracy"] = best_acc

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    model.load_state_dict(best_state)
    print("\nTraining completed.")
    print(f"Best validation macro-F1: {best_f1:.4f} (accuracy {best_acc:.4f})")
    return model, history
