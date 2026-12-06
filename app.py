"""NeuroVision AI - entry point.  Run with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="NeuroVision AI", page_icon="🧠", layout="wide")

from utils.auth import login_gate, logout_button
from utils.database import create_database
from utils.ui import load_css

load_css()
username = login_gate()      # stops here until the user has signed in
create_database()

PAGES = {
    "🏠 Home": "home",
    "📈 Dashboard": "dashboard",
    "🧠 Prediction": "prediction",
    "🔍 Compare Scans": "compare",
    "🗂 Batch Analysis": "batch",
    "📋 Prediction History": "history",
    "📊 Model Performance": "performance",
    "ℹ️ About Project": "about",
}

with st.sidebar:
    st.markdown("### 🧠 NeuroVision AI")
    st.caption(f"Signed in as **{username}**")
    choice = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.divider()
    logout_button()


@st.cache_resource(show_spinner="Loading Vision Transformer...")
def load_model():
    """Model and Grad-CAM are created together, once per server (hooks are registered only once)."""
    from predict import Predictor
    from utils.gradcam_utils import ViTGradCAM

    predictor = Predictor()
    return predictor, ViTGradCAM(predictor)


page = PAGES[choice]

if page == "home":
    from views import home
    home.render()

elif page == "dashboard":
    from views import dashboard
    dashboard.render()

elif page == "prediction":
    from views import prediction
    predictor, gradcam = load_model()
    prediction.render(predictor, gradcam, username)

elif page == "compare":
    from views import compare
    predictor, gradcam = load_model()
    compare.render(predictor, gradcam)

elif page == "batch":
    from views import batch
    predictor, _ = load_model()
    batch.render(predictor, username)

elif page == "history":
    from views import history
    history.render()

elif page == "performance":
    from views import performance
    performance.render()

else:
    from views import about
    about.render()
