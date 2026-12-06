"""Sample scans and a reusable 'upload or pick a sample' widget."""
from pathlib import Path

import streamlit as st

from utils.ui import CLASSES

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "samples"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
UPLOAD_TYPES = ["jpg", "jpeg", "png"]


def true_class_from_name(stem):
    """Sample files are named <ClassName>_<n>.jpg, e.g. NonDemented_1.jpg"""
    return next((c for c in CLASSES if stem.startswith(c)), None)


def _from_dataset(per_class=2):
    """Fallback: take the first few images of each class from dataset/test."""
    found = {}
    test_dir = ROOT / "dataset" / "test"
    if test_dir.exists():
        for class_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
            for i, f in enumerate(files[:per_class], start=1):
                stem = f"{class_dir.name}_{i}"
                found[stem] = (f, true_class_from_name(stem))
    return found


def list_samples():
    """
    Returns {display name: (path, true_class_or_None)}.
    Uses the samples/ folder; if it is empty, falls back to dataset/test.
    """
    found = {}
    if SAMPLE_DIR.exists():
        for path in sorted(SAMPLE_DIR.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                found[path.stem] = (path, true_class_from_name(path.stem))
    return found or _from_dataset()


def image_input(label, key):
    """
    Lets the user upload an MRI or pick a sample scan.
    Returns {"bytes", "name", "true"} or None when nothing is chosen yet.
    """
    mode = st.radio(label, ["Upload", "Sample scan"], horizontal=True, key=f"{key}_mode")

    if mode == "Upload":
        uploaded = st.file_uploader(
            "MRI image", type=UPLOAD_TYPES, key=f"{key}_file", label_visibility="collapsed"
        )
        if uploaded is None:
            return None
        return {"bytes": uploaded.getvalue(), "name": uploaded.name, "true": None}

    samples = list_samples()
    if not samples:
        st.info("No sample scans found. Check that dataset/test exists, or run:  python make_samples.py")
        return None
    choice = st.selectbox("Sample scan", list(samples), key=f"{key}_sample")
    path, true_class = samples[choice]
    return {"bytes": path.read_bytes(), "name": choice, "true": true_class}
