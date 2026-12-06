"""Cheap input checks so obviously wrong images are not classified."""
import numpy as np


def check_mri_image(image):
    """
    Heuristic check that an image looks like a greyscale brain MRI slice.
    Returns (ok, message). This is a safety net, not a medical-grade validator.
    """
    width, height = image.size
    if min(width, height) < 64:
        return False, "The image is too small (minimum 64 x 64 pixels)."

    rgb = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0

    colour_spread = float((rgb.max(axis=2) - rgb.min(axis=2)).mean())
    if colour_spread > 0.08:
        return False, "This looks like a colour photo. MRI slices are normally greyscale."

    gray = rgb.mean(axis=2)
    if float((gray < 0.08).mean()) < 0.10:
        return False, "No dark background found. Brain MRI slices usually have a black border."

    if float(gray.std()) < 0.05:
        return False, "The image has very little contrast."

    return True, "OK"
