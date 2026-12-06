"""One place that turns an image into prediction + probabilities (+ Grad-CAM)."""
from io import BytesIO

import numpy as np
from PIL import Image

from utils.ui import CLASSES, severity_index


def load_image(data):
    return Image.open(BytesIO(data)).convert("RGB")


def analyze_image(predictor, gradcam, image, with_cam=True):
    result = predictor.predict(image)
    probs = np.asarray(result["probabilities"], dtype=float).ravel()
    prob_pct = {c: round(float(p) * 100, 2) for c, p in zip(CLASSES, probs)}

    out = {
        "prediction": result["prediction"],
        "confidence": float(result["confidence"]),
        "prob_pct": prob_pct,
        "severity": severity_index(prob_pct),
    }
    if with_cam and gradcam is not None:
        rgb_img, cam_full, cam_masked = gradcam.generate_cam(image)
        out.update(rgb_img=rgb_img, cam_full=cam_full, cam_masked=cam_masked)
    return out
