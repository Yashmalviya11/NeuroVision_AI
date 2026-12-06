"""
Evaluate the trained model on the held-out test set and write everything the
Model Performance page needs into reports/.

    python evaluate_model.py --model models/best_model.pth --test-dir dataset/test
"""
import argparse
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize

from utils.dataset import get_test_loader
from utils.model_loader import load_model

SEVERITY = {"NonDemented": 0, "VeryMildDemented": 1, "MildDemented": 2, "ModerateDemented": 3}
BG, FG = "#111c2b", "#e2e8f0"


def expected_calibration_error(probs, labels, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, curve = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            acc, avg_conf = correct[mask].mean(), conf[mask].mean()
            ece += mask.mean() * abs(acc - avg_conf)
            curve.append((avg_conf, acc))
    return float(ece), curve


def _style(ax, fig):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best_model.pth")
    parser.add_argument("--test-dir", default="dataset/test")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader, classes = get_test_loader(args.test_dir, batch_size=args.batch_size)
    n_classes = len(classes)

    model = load_model(n_classes, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_labels.append(labels.numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = probs.argmax(1)

    # ---------------- Metrics ----------------
    acc = accuracy_score(labels, preds)
    p, r, f, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(n_classes)), zero_division=0
    )
    p_m, r_m, f_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)

    severity = [SEVERITY.get(c, i) for i, c in enumerate(classes)]
    qwk = cohen_kappa_score(
        [severity[i] for i in labels], [severity[i] for i in preds], weights="quadratic"
    )

    y_bin = label_binarize(labels, classes=list(range(n_classes)))
    per_class_auc = {}
    for i, name in enumerate(classes):
        try:
            per_class_auc[name] = float(roc_auc_score(y_bin[:, i], probs[:, i]))
        except ValueError:
            per_class_auc[name] = None
    valid = [v for v in per_class_auc.values() if v is not None]
    auc_macro = float(np.mean(valid)) if valid else None

    ece, calib_curve = expected_calibration_error(probs, labels)

    metrics = {
        "accuracy": round(acc * 100, 2),
        "precision": round(p_m * 100, 2),
        "recall": round(r_m * 100, 2),
        "f1_score": round(f_m * 100, 2),
        "average": "macro",
        "qwk": round(float(qwk), 3),
        "roc_auc_macro": round(auc_macro, 3) if auc_macro is not None else None,
        "ece": round(ece, 3),
        "n_test": int(len(labels)),
        "classes": list(classes),
        "per_class": {
            name: {
                "precision": round(float(p[i]) * 100, 2),
                "recall": round(float(r[i]) * 100, 2),
                "f1": round(float(f[i]) * 100, 2),
                "auc": round(per_class_auc[name], 3) if per_class_auc[name] is not None else None,
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=4)

    # ---------------- Confusion matrix ----------------
    cm = confusion_matrix(labels, preds, labels=list(range(n_classes)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _style(ax, fig)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_classes), classes, rotation=30, ha="right")
    ax.set_yticks(range(n_classes), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#0b1626")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "confusion_matrix.png"), dpi=160)
    plt.close(fig)

    # ---------------- ROC curves ----------------
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _style(ax, fig)
    for i, name in enumerate(classes):
        if per_class_auc[name] is None:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC {per_class_auc[name]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#64748b")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (one-vs-rest)")
    ax.legend(facecolor=BG, labelcolor=FG, edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "roc_curves.png"), dpi=160)
    plt.close(fig)

    # ---------------- Reliability diagram ----------------
    fig, ax = plt.subplots(figsize=(6, 5))
    _style(ax, fig)
    if calib_curve:
        xs, ys = zip(*calib_curve)
        ax.plot(xs, ys, "o-", color="#5fb1ff", label="Model")
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability diagram (ECE {ece:.3f})")
    ax.legend(facecolor=BG, labelcolor=FG, edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "calibration.png"), dpi=160)
    plt.close(fig)

    # Copy training history next to the reports so it can be committed/deployed.
    history = "outputs/history/training_history.json"
    if os.path.exists(history):
        shutil.copy(history, os.path.join(args.out, "training_history.json"))

    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
    print(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()
