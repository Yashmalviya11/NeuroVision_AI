import streamlit as st

from utils.ui import page_header


def _card(title, items):
    bullets = "".join(f"<li>{i}</li>" for i in items)
    st.markdown(
        f'<div class="card"><h4>{title}</h4><ul>{bullets}</ul></div>',
        unsafe_allow_html=True,
    )


def render():
    page_header(
        "About NeuroVision AI",
        "🧠 About this project",
        "An explainable AI platform that estimates the Alzheimer's stage shown on an MRI brain scan "
        "and shows which regions drove the decision.",
    )

    st.markdown(
        '<div class="card"><h4>Overview</h4><p>NeuroVision AI classifies MRI slices into four stages '
        "with a Vision Transformer, explains each prediction with Grad-CAM, stores results in a patient "
        "database and produces a PDF report. It is a decision-support tool for learning and research, "
        "not a medical device.</p></div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        _card("🎯 Objectives", [
            "Estimate the Alzheimer's stage from an MRI slice",
            "Make predictions transparent with Explainable AI",
            "Track patients and their scans over time",
            "Generate a clear PDF report",
        ])
        _card("🤖 AI model", [
            "Vision Transformer (ViT-Small, patch 16)",
            "Transfer learning from ImageNet",
            "Class-weighted loss and a separate validation split",
            "Grad-CAM explanations",
        ])
    with right:
        _card("🛠 Technology", [
            "Python, PyTorch, timm",
            "Streamlit, Plotly",
            "OpenCV, pytorch-grad-cam",
            "SQLite, ReportLab",
        ])
        _card("📂 Dataset classes", [
            "Non Demented",
            "Very Mild Demented",
            "Mild Demented",
            "Moderate Demented",
        ])

    _card("✨ Features", [
        "Secure sign-in with lockout after repeated failures",
        "Input check that rejects images that are not MRI-like",
        "Prediction with probabilities, severity index and low-confidence warning",
        "Interactive Grad-CAM with brain-only and full-image views",
        "Patient history, filters, timeline per patient and CSV export",
        "One-click sample scans for demos, with the true class revealed after analysis",
        "Compare two scans: stage change, probability shift and attention difference",
        "Batch analysis of many scans with CSV export and optional save to history",
        "Live dashboard with scans per day, stage mix, age and gender breakdown, and a review queue",
        "PDF report with MRI, heatmap and probabilities",
        "Model evaluation with per-class metrics, ROC and calibration",
    ])

    _card("⚠️ Limitations", [
        "Classifies the stage shown on one 2D slice; it does not forecast future disease",
        "Trained on a public dataset; not validated on other scanners or hospitals",
        "Output must always be reviewed by a qualified neurologist or radiologist",
    ])
