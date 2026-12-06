import re
from datetime import datetime
from io import BytesIO

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from utils.database import save_prediction
from utils.gradcam_utils import ViTGradCAM
from utils.pdf_report import generate_pdf_bytes
from utils.samples import image_input
from utils.ui import (
    CLASSES, STAGE_META, STAGE_ORDER, page_header, severity_index,
    stage_badge, stage_color, stage_label, style_fig,
)
from utils.validation import check_mri_image

PATIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
LOW_CONFIDENCE = 70.0
MODEL_VERSION = "vit_small_patch16_224"


def render(predictor, gradcam, username):
    page_header(
        "Neurological AI analysis",
        "MRI brain scan analysis",
        "Enter the patient details, upload an MRI slice and review the AI stage estimate with its explanation.",
    )

    left, right = st.columns(2, gap="large")

    # The image source is created first so the form below can use it.
    with right:
        source = image_input("MRI image source", "pred")
        if source is not None:
            st.image(source["bytes"], caption=source["name"], width=340)

    with left:
        with st.form("patient_form"):
            st.markdown("#### 👤 Patient information")
            demo = st.session_state.get("pred_mode") == "Sample scan"
            name = st.text_input("Patient name", value="Demo Patient" if demo else "", max_chars=80)
            patient_id = st.text_input(
                "Patient ID", value="DEMO-001" if demo else "", max_chars=40,
                help="Letters, numbers, hyphen and underscore only.",
            )
            c1, c2 = st.columns(2)
            age = c1.number_input("Age", min_value=1, max_value=120, value=60)
            gender = c2.selectbox("Gender", ["Male", "Female", "Other"])
            force = st.checkbox("Analyze even if the image does not look like a brain MRI")
            submitted = st.form_submit_button("🧠 Analyze MRI")

    if submitted:
        _run_analysis(predictor, gradcam, username, source, name, patient_id, age, gender, force)

    analysis = st.session_state.get("analysis")
    if analysis:
        st.divider()
        _show_results(analysis)


# ----------------------------------------------------------------------
def _run_analysis(predictor, gradcam, username, source, name, patient_id, age, gender, force):
    name, patient_id = name.strip(), patient_id.strip()

    if not name or not patient_id:
        st.error("Enter the patient name and patient ID.")
        return
    if not PATIENT_ID_PATTERN.match(patient_id):
        st.error("Patient ID can only contain letters, numbers, hyphens and underscores.")
        return
    if source is None:
        st.error("Choose an MRI image first (upload one or pick a sample scan).")
        return

    try:
        image = Image.open(BytesIO(source["bytes"])).convert("RGB")
    except Exception:
        st.error("This file could not be read as an image. Upload a JPG or PNG.")
        return

    ok, message = check_mri_image(image)
    if not ok and not force:
        st.warning(f"{message} Tick 'Analyze even if the image does not look like a brain MRI' to continue anyway.")
        return

    with st.status("Analyzing MRI...", expanded=True) as status:
        st.write("Running the Vision Transformer...")
        result = predictor.predict(image)

        st.write("Generating the Grad-CAM explanation...")
        rgb_img, cam_full, cam_masked = gradcam.generate_cam(image)

        probs = np.asarray(result["probabilities"], dtype=float).ravel()
        prob_pct = {c: round(float(p) * 100, 2) for c, p in zip(CLASSES, probs)}
        prediction = result["prediction"]
        confidence = float(result["confidence"])

        st.write("Saving the record and building the report...")
        record_id = save_prediction(
            patient_id=patient_id,
            patient_name=name,
            age=int(age),
            gender=gender,
            prediction=prediction,
            confidence=confidence,
            scan_date=datetime.now().strftime("%d-%m-%Y %H:%M"),
            probabilities=prob_pct,
            model_version=MODEL_VERSION,
            created_by=username,
        )
        pdf_bytes = generate_pdf_bytes(
            patient_name=name,
            patient_id=patient_id,
            age=int(age),
            gender=gender,
            prediction=prediction,
            confidence=confidence,
            probabilities=prob_pct,
            mri_image=image,
            overlay_image=ViTGradCAM.blend(rgb_img, cam_masked, 0.5),
        )
        status.update(label="Analysis complete", state="complete", expanded=False)

    st.session_state["analysis"] = {
        "patient_name": name,
        "patient_id": patient_id,
        "prediction": prediction,
        "confidence": confidence,
        "prob_pct": prob_pct,
        "severity": severity_index(prob_pct),
        "rgb_img": rgb_img,
        "cam_full": cam_full,
        "cam_masked": cam_masked,
        "pdf": pdf_bytes,
        "record_id": record_id,
        "true_class": source.get("true"),
    }


# ----------------------------------------------------------------------
def _show_results(a):
    head, clear = st.columns([5, 1])
    head.markdown(f"### Results for {a['patient_name']} ({a['patient_id']})")
    if clear.button("Clear results"):
        del st.session_state["analysis"]
        st.rerun()

    tab_result, tab_explain, tab_3d, tab_report = st.tabs(
        ["Result", "Explainability", "3D attention", "Report"]
    )

    with tab_result:
        _result_tab(a)
    with tab_explain:
        _explain_tab(a)
    with tab_3d:
        _attention_3d_tab(a)
    with tab_report:
        st.write("The PDF contains the patient details, probabilities, the MRI and the Grad-CAM overlay.")
        st.download_button(
            "📄 Download medical report (PDF)",
            data=a["pdf"],
            file_name=f"{a['patient_id']}_report.pdf",
            mime="application/pdf",
        )

    st.caption(
        "⚠️ AI decision-support output, not a diagnosis. It classifies the stage visible on this "
        "image and does not predict future disease. Final diagnosis must be made by a qualified "
        "neurologist or radiologist."
    )


def _result_tab(a):
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(stage_badge(a["prediction"]), unsafe_allow_html=True)
        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Confidence", f"{a['confidence']:.1f}%")
        m2.metric("Severity index", f"{a['severity']:.2f} / 3")
        if a["confidence"] < LOW_CONFIDENCE:
            st.warning("Low confidence. Treat this result as uncertain and refer the scan to a specialist.")
        st.caption(f"Saved to history as record #{a['record_id']}.")
        if a.get("true_class"):
            verdict = "The model was correct." if a["true_class"] == a["prediction"] else "The model got this one wrong."
            st.info(f"True class of this sample: **{stage_label(a['true_class'])}**. {verdict}")

    with col2:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(a["severity"], 2),
            title={"text": "Severity index (probability-weighted)"},
            gauge={
                "axis": {"range": [0, 3], "tickvals": [0, 1, 2, 3],
                         "ticktext": ["Non", "Very mild", "Mild", "Moderate"]},
                "bar": {"color": "#5fb1ff"},
                "steps": [
                    {"range": [0, 1], "color": "rgba(34,197,94,.30)"},
                    {"range": [1, 2], "color": "rgba(234,179,8,.30)"},
                    {"range": [2, 2.5], "color": "rgba(249,115,22,.30)"},
                    {"range": [2.5, 3], "color": "rgba(239,68,68,.30)"},
                ],
            },
        ))
        st.plotly_chart(style_fig(gauge, height=280))

    st.markdown("#### Class probabilities")
    bar = go.Figure(go.Bar(
        x=[a["prob_pct"].get(c, 0.0) for c in STAGE_ORDER],
        y=[stage_label(c) for c in STAGE_ORDER],
        orientation="h",
        marker_color=[stage_color(c) for c in STAGE_ORDER],
        text=[f"{a['prob_pct'].get(c, 0.0):.1f}%" for c in STAGE_ORDER],
        textposition="outside",
    ))
    bar.update_xaxes(range=[0, 110], title="Probability (%)")
    bar.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(bar, height=280))


def _explain_tab(a):
    c1, c2 = st.columns(2)
    view = c1.radio("Heatmap area", ["Brain region only", "Full image"], horizontal=True)
    opacity = c2.slider("Overlay strength", 0.1, 0.9, 0.5, 0.05)

    cam = a["cam_masked"] if view == "Brain region only" else a["cam_full"]

    col1, col2, col3 = st.columns(3)
    col1.image(a["rgb_img"], caption="Original MRI", clamp=True)
    col2.image(ViTGradCAM.colorize(cam), caption="Grad-CAM heatmap")
    col3.image(ViTGradCAM.blend(a["rgb_img"], cam, opacity), caption="Overlay")

    st.info(
        f"**Prediction:** {stage_label(a['prediction'])} ({a['confidence']:.1f}% confidence)\n\n"
        "- 🔴 Red and yellow areas influenced the prediction most.\n"
        "- 🔵 Blue areas influenced it least.\n"
        "- **Brain region only** hides activity on the black background. Switch to **Full image** to check "
        "that the model is not relying on borders or artefacts: a trustworthy prediction should "
        "highlight brain tissue."
    )


def _attention_3d_tab(a):
    st.caption(
        "The heatmap as a 3D landscape: taller peaks mean the model paid more attention there. "
        "Drag to rotate, scroll to zoom."
    )
    c1, c2 = st.columns(2)
    view = c1.radio("Heatmap area", ["Brain region only", "Full image"],
                    horizontal=True, key="cam3d_view")
    color_by = c2.radio("Colour surface by", ["Attention", "MRI brightness"],
                        horizontal=True, key="cam3d_color")

    cam = a["cam_masked"] if view == "Brain region only" else a["cam_full"]
    z = cam[::2, ::2]
    mri = a["rgb_img"][::2, ::2].mean(axis=2)

    fig = go.Figure(go.Surface(
        z=z,
        surfacecolor=z if color_by == "Attention" else mri,
        colorscale="Jet" if color_by == "Attention" else "Gray",
        colorbar=dict(title=color_by),
    ))
    fig.update_layout(
        height=560,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False, autorange="reversed"),
            zaxis=dict(title="Attention", range=[0, 1.05]),
            aspectratio=dict(x=1, y=1, z=0.55),
            bgcolor="rgba(0,0,0,0)",
            camera=dict(eye=dict(x=1.5, y=-1.6, z=1.1)),
        ),
    )
    st.plotly_chart(fig)
