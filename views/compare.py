import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils.analysis import analyze_image, load_image
from utils.gradcam_utils import ViTGradCAM
from utils.samples import image_input
from utils.ui import (
    STAGE_ORDER, page_header, severity_of, stage_badge, stage_color, stage_label, style_fig,
)


def render(predictor, gradcam):
    page_header(
        "Progression check",
        "Compare two scans",
        "Put an earlier and a later scan side by side to see how the predicted stage, "
        "the probabilities and the model's attention changed.",
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("#### Scan A (earlier)")
        a = image_input("Source for scan A", "cmpA")
        if a:
            st.image(a["bytes"], caption=a["name"], width=300)
    with col_b:
        st.markdown("#### Scan B (later)")
        b = image_input("Source for scan B", "cmpB")
        if b:
            st.image(b["bytes"], caption=b["name"], width=300)

    if st.button("🔍 Compare scans", disabled=(a is None or b is None)):
        with st.status("Comparing...", expanded=False) as status:
            res_a = analyze_image(predictor, gradcam, load_image(a["bytes"]))
            res_b = analyze_image(predictor, gradcam, load_image(b["bytes"]))
            status.update(label="Comparison complete", state="complete")
        st.session_state["compare"] = {"a": res_a, "b": res_b, "name_a": a["name"], "name_b": b["name"]}

    result = st.session_state.get("compare")
    if result:
        st.divider()
        _show(result)


def _show(r):
    a, b = r["a"], r["b"]
    delta = b["severity"] - a["severity"]
    step = severity_of(b["prediction"]) - severity_of(a["prediction"])

    if step > 0:
        verdict = f"Stage moved **{stage_label(a['prediction'])} → {stage_label(b['prediction'])}** (more advanced)."
        st.warning(verdict)
    elif step < 0:
        verdict = f"Stage moved **{stage_label(a['prediction'])} → {stage_label(b['prediction'])}** (less advanced)."
        st.success(verdict)
    else:
        st.info(f"Both scans are classified as **{stage_label(a['prediction'])}**. "
                f"The severity index changed by {delta:+.2f}.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Severity index A", f"{a['severity']:.2f}")
    m2.metric("Severity index B", f"{b['severity']:.2f}", f"{delta:+.2f}", delta_color="inverse")
    m3.metric("Confidence A → B", f"{a['confidence']:.0f}% → {b['confidence']:.0f}%")

    diff = b["cam_masked"] - a["cam_masked"]
    diff_img = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * (diff + 1) / 2), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
    )

    c1, c2, c3 = st.columns(3)
    c1.image(ViTGradCAM.blend(a["rgb_img"], a["cam_masked"], 0.5), caption=f"A: {r['name_a']}")
    c1.markdown(stage_badge(a["prediction"]), unsafe_allow_html=True)
    c2.image(diff_img, caption="Attention difference (B minus A)")
    c2.caption("Red: the model looks here more in B. Blue: it looks here less in B.")
    c3.image(ViTGradCAM.blend(b["rgb_img"], b["cam_masked"], 0.5), caption=f"B: {r['name_b']}")
    c3.markdown(stage_badge(b["prediction"]), unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_bar(name="Scan A", x=[stage_label(c) for c in STAGE_ORDER],
                y=[a["prob_pct"].get(c, 0) for c in STAGE_ORDER], marker_color="#64748b")
    fig.add_bar(name="Scan B", x=[stage_label(c) for c in STAGE_ORDER],
                y=[b["prob_pct"].get(c, 0) for c in STAGE_ORDER], marker_color="#5fb1ff")
    fig.update_layout(barmode="group", title="Class probabilities", yaxis_title="Probability (%)")
    st.plotly_chart(style_fig(fig, height=360))

    st.caption(
        "⚠️ Only compare scans of the same patient at a similar slice position. Different slices or "
        "scanners can change the result without any change in the disease. AI output, not a diagnosis."
    )
