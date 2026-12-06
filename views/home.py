import streamlit as st

from utils.brain3d import build_scene

SPEEDS = {"Slow": 52, "Normal": 32, "Fast": 18}

COPY = (
    '<div class="nv-copy">'
    '<div class="nv-tag">AI-powered neurological analysis</div>'
    '<div class="nv-title">NeuroVision AI</div>'
    '<div class="nv-sub">Predicting tomorrow\'s clarity with today\'s data.</div>'
    '<div class="nv-desc">Upload an MRI brain scan. A Vision Transformer estimates the Alzheimer\'s stage '
    "and Explainable AI shows which regions of the brain drove the decision.</div>"
    '<div class="nv-chips"><span>Vision Transformer</span><span>MRI analysis</span><span>Explainable AI</span></div>'
    "</div>"
)

STEPS = [
    ("1", "Upload", "Add the patient details and an MRI slice."),
    ("2", "Analyze", "The Vision Transformer returns the stage and class probabilities."),
    ("3", "Explain", "See the Grad-CAM heatmap, also as a 3D attention surface."),
    ("4", "Track", "Follow the patient over time and download the PDF report."),
]

STEP_CSS = (
    "<style>.nv-step{background:#111c2b;border:1px solid rgba(95,177,255,.16);border-radius:14px;padding:20px;"
    "min-height:150px;transition:transform .3s,border-color .3s,box-shadow .3s}"
    ".nv-step:hover{transform:translateY(-6px);border-color:rgba(95,177,255,.6);box-shadow:0 12px 30px rgba(30,120,255,.15)}"
    ".nv-step b{color:#5fb1ff;font-size:22px}.nv-step h4{color:#e2e8f0;margin:6px 0 8px 0;font-size:19px}"
    ".nv-step p{color:#94a3b8;margin:0;font-size:14px;line-height:1.6}</style>"
)


def render():
    hero = st.container()

    c1, c2 = st.columns(2)
    speed = c1.select_slider("Rotation speed", options=list(SPEEDS), value="Normal")
    quality = c2.select_slider("Quality (lower = smoother)", options=["Light", "Normal", "High"], value="Light")
    t1, t2, t3 = st.columns(3)
    hippo = t1.toggle("Highlight hippocampus", value=True)
    rings = t2.toggle("Orbit rings (heavier)", value=False)
    scan = t3.toggle("MRI scan beam (heaviest)", value=False)

    with hero:
        st.markdown(
            build_scene(height=620, duration=SPEEDS[speed], scan=scan, hippo=hippo,
                        copy_html=COPY, bx=72, quality=quality, rings=rings),
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(STEP_CSS, unsafe_allow_html=True)
    cols = st.columns(4)
    for col, (num, title, text) in zip(cols, STEPS):
        col.markdown(
            f'<div class="nv-step"><b>{num}</b><h4>{title}</h4><p>{text}</p></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    st.info("Open **🧠 Prediction** in the sidebar to analyze a scan.")
