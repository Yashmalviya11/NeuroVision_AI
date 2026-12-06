import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.ui import page_header, style_fig

SEARCH_DIRS = ["reports", ".", "outputs/history"]


def _find(name):
    for directory in SEARCH_DIRS:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return None


def render():
    page_header(
        "Evaluation",
        "Model performance",
        "Results on the held-out test set. Averages are macro averages, so every class counts equally.",
    )

    metrics_path = _find("metrics.json")
    if metrics_path is None:
        st.warning("No metrics found. Run `python evaluate_model.py` first.")
        return
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    # ---------------- Headline metrics ----------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']}%")
    c2.metric("Precision", f"{metrics['precision']}%")
    c3.metric("Recall", f"{metrics['recall']}%")
    c4.metric("F1 score", f"{metrics['f1_score']}%")

    extra = [
        ("Quadratic weighted kappa", metrics.get("qwk")),
        ("ROC-AUC (macro)", metrics.get("roc_auc_macro")),
        ("Calibration error (ECE)", metrics.get("ece")),
        ("Test images", metrics.get("n_test")),
    ]
    extra = [(k, v) for k, v in extra if v is not None]
    if extra:
        cols = st.columns(len(extra))
        for col, (label, value) in zip(cols, extra):
            col.metric(label, value)

    tab_class, tab_curves, tab_conf, tab_info = st.tabs(
        ["Per-class results", "Training curves", "Confusion matrix and ROC", "Model information"]
    )

    # ---------------- Per class ----------------
    with tab_class:
        per_class = metrics.get("per_class")
        if per_class:
            st.dataframe(pd.DataFrame(per_class).T.rename_axis("Class"))
            st.caption("A low score on one class (usually Moderate, which has few images) can hide inside an overall average.")
        else:
            st.info("Re-run `python evaluate_model.py` to get per-class results.")

    # ---------------- Curves ----------------
    with tab_curves:
        history_path = _find("training_history.json")
        if history_path:
            with open(history_path, encoding="utf-8") as f:
                h = json.load(f)
            epochs = list(range(1, len(h["train_loss"]) + 1))

            loss = go.Figure()
            loss.add_scatter(x=epochs, y=h["train_loss"], name="Train")
            loss.add_scatter(x=epochs, y=h["val_loss"], name="Validation")
            loss.update_layout(title="Loss", xaxis_title="Epoch")

            acc = go.Figure()
            acc.add_scatter(x=epochs, y=h["train_accuracy"], name="Train")
            acc.add_scatter(x=epochs, y=h["val_accuracy"], name="Validation")
            acc.update_layout(title="Accuracy", xaxis_title="Epoch")

            a, b = st.columns(2)
            a.plotly_chart(style_fig(loss, height=340))
            b.plotly_chart(style_fig(acc, height=340))
        else:
            st.info("training_history.json not found. It is created when you train, and copied to reports/ by evaluate_model.py.")

    # ---------------- Confusion / ROC ----------------
    with tab_conf:
        for filename, caption in [
            ("confusion_matrix.png", "Confusion matrix"),
            ("roc_curves.png", "ROC curves (one-vs-rest)"),
            ("calibration.png", "Reliability diagram"),
        ]:
            path = _find(filename)
            if path:
                st.image(path, caption=caption, width=720)

    # ---------------- Info ----------------
    with tab_info:
        info = {
            "Model": "Vision Transformer (ViT-Small)",
            "Architecture": "vit_small_patch16_224 (timm, ImageNet pretrained)",
            "Image size": "224 x 224",
            "Classes": ", ".join(metrics.get("classes", [])) or "4",
            "Optimizer": "AdamW",
            "Loss": "Class-weighted cross-entropy",
            "Early stopping": "Validation macro-F1, patience 5",
            "Dataset": "MRI Brain Alzheimer's dataset",
        }
        st.dataframe(pd.DataFrame(list(info.items()), columns=["Setting", "Value"]), hide_index=True)

        with st.expander("Limitations"):
            st.markdown(
                "- The model classifies the stage shown on **one 2D slice**. It does not predict who will develop Alzheimer's later.\n"
                "- Public Kaggle-style datasets may contain several slices from the same patient, which can make scores look better than they would on new patients.\n"
                "- Not validated on other scanners or hospitals. Not a medical device."
            )
