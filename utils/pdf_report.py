"""Builds the PDF report in memory (no files written, no user-controlled filenames)."""
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

STAGES = [
    ("NonDemented", "Non Demented", "#16a34a"),
    ("VeryMildDemented", "Very Mild Demented", "#ca8a04"),
    ("MildDemented", "Mild Demented", "#ea580c"),
    ("ModerateDemented", "Moderate Demented", "#dc2626"),
]
LABELS = {k: v for k, v, _ in STAGES}
COLORS = {k: c for k, _, c in STAGES}

DISCLAIMER = (
    "This report was generated automatically by NeuroVision AI (Vision Transformer with Grad-CAM). "
    "It is a decision-support aid, not a diagnosis. It classifies the stage shown on a single "
    "image and does not predict future disease. Final diagnosis must be made by a qualified "
    "neurologist or radiologist."
)


def _png_buffer(img):
    if isinstance(img, np.ndarray):
        img = PILImage.fromarray(img.astype("uint8"))
    buf = BytesIO()
    img.convert("RGB").resize((224, 224)).save(buf, format="PNG")
    buf.seek(0)
    return buf


def generate_pdf_bytes(
    patient_name,
    patient_id,
    age,
    gender,
    prediction,
    confidence,
    probabilities=None,          # dict: class name -> percent
    mri_image=None,              # PIL image or numpy array
    overlay_image=None,          # numpy array (Grad-CAM overlay)
    model_version="ViT-Small (vit_small_patch16_224)",
):
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=10, leading=14)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=11,
                           textColor=colors.HexColor("#555555"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#0b3a66"))

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, title="NeuroVision AI Report",
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
    )

    story = [
        Paragraph("NeuroVision AI - MRI Analysis Report", styles["Title"]),
        Paragraph(f"Generated on {datetime.now():%d %b %Y, %H:%M}", small),
        Spacer(1, 14),
    ]

    # Patient details
    info = Table(
        [
            ["Patient name", str(patient_name)],
            ["Patient ID", str(patient_id)],
            ["Age", str(age)],
            ["Gender", str(gender)],
            ["Model", model_version],
        ],
        colWidths=[4 * cm, 12 * cm],
    )
    info.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef4fb")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d6e4")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [info, Spacer(1, 16)]

    # Result
    label = LABELS.get(prediction, str(prediction))
    color = COLORS.get(prediction, "#0b3a66")
    story.append(Paragraph("Result", h2))
    story.append(Paragraph(
        f'<font color="{color}"><b>{escape(label)}</b></font> '
        f"with {float(confidence):.1f}% confidence", body))
    story.append(Spacer(1, 10))

    # Probabilities
    if probabilities:
        rows = [["Class", "Probability (%)"]]
        for key, name, _ in STAGES:
            rows.append([name, f"{float(probabilities.get(key, 0)):.2f}"])
        table = Table(rows, colWidths=[8 * cm, 4 * cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3a66")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d6e4")),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ]))
        story += [Paragraph("Class probabilities", h2), table, Spacer(1, 14)]

    # Images
    if mri_image is not None and overlay_image is not None:
        size = 7 * cm
        images = Table(
            [
                [Image(_png_buffer(mri_image), width=size, height=size),
                 Image(_png_buffer(overlay_image), width=size, height=size)],
                [Paragraph("Original MRI", small), Paragraph("Grad-CAM overlay", small)],
            ],
            colWidths=[8 * cm, 8 * cm],
        )
        story += [Paragraph("Explainability", h2), images, Spacer(1, 14)]

    story.append(Paragraph(escape(DISCLAIMER), small))
    doc.build(story)
    return buf.getvalue()
