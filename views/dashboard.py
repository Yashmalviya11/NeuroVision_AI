import pandas as pd
import plotly.express as px
import streamlit as st

from utils.database import get_predictions
from utils.ui import STAGE_META, STAGE_ORDER, page_header, stage_color, stage_label, style_fig

LOW_CONFIDENCE = 70.0
AGE_BINS = [0, 59, 69, 79, 120]
AGE_LABELS = ["Under 60", "60-69", "70-79", "80+"]


def render():
    page_header(
        "Overview",
        "Live dashboard",
        "The state of the whole database at a glance. Turn on auto-refresh to watch new scans arrive.",
    )
    auto = st.toggle("Auto-refresh every 10 seconds", value=False)
    if auto and hasattr(st, "fragment"):
        st.fragment(run_every=10)(_body)()
    else:
        _body()


def _body():
    df = get_predictions()
    if df.empty:
        st.info("No scans yet. Analyze a scan on the Prediction page and the dashboard fills up.")
        return

    dated = df.dropna(subset=["scan_dt"])
    today = pd.Timestamp.now().normalize()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("🧾 Total scans", len(df))
    k2.metric("👥 Patients", df["patient_id"].nunique())
    k3.metric("📅 Scans today", int((dated["scan_dt"].dt.normalize() == today).sum()))
    k4.metric("📈 Avg confidence", f"{df['confidence'].mean():.1f}%")
    k5.metric("⚠️ Needs review", int(((df["confidence"] < LOW_CONFIDENCE) | (df["prediction"] == "ModerateDemented")).sum()))

    colors = {stage_label(k): stage_color(k) for k in STAGE_META}
    left, right = st.columns([1.4, 1], gap="large")

    with left:
        if len(dated):
            daily = dated.groupby(dated["scan_dt"].dt.date).size().reset_index(name="Scans")
            daily.columns = ["Date", "Scans"]
            line = px.line(daily, x="Date", y="Scans", markers=True, title="Scans per day")
            line.update_traces(line_color="#5fb1ff")
            st.plotly_chart(style_fig(line, height=340))
        else:
            st.caption("No dated scans to chart yet.")

    with right:
        counts = df["prediction"].value_counts().reset_index()
        counts.columns = ["Prediction", "Count"]
        counts["Stage"] = counts["Prediction"].map(stage_label)
        pie = px.pie(counts, values="Count", names="Stage", hole=0.5, color="Stage",
                     color_discrete_map=colors, title="Stage mix")
        st.plotly_chart(style_fig(pie, height=340))

    a, b = st.columns(2, gap="large")
    aged = df.dropna(subset=["age"]).copy()
    with a:
        if len(aged):
            aged["Age group"] = pd.cut(aged["age"], bins=AGE_BINS, labels=AGE_LABELS)
            aged["Stage"] = aged["prediction"].map(stage_label)
            bar = px.histogram(aged, x="Age group", color="Stage", color_discrete_map=colors,
                               category_orders={"Age group": AGE_LABELS,
                                                "Stage": [stage_label(c) for c in STAGE_ORDER]},
                               title="Stage by age group")
            bar.update_layout(yaxis_title="Scans")
            st.plotly_chart(style_fig(bar, height=320))
    with b:
        gen = df.copy()
        gen["Stage"] = gen["prediction"].map(stage_label)
        gbar = px.histogram(gen, x="gender", color="Stage", color_discrete_map=colors,
                            category_orders={"Stage": [stage_label(c) for c in STAGE_ORDER]},
                            title="Stage by gender")
        gbar.update_layout(xaxis_title="Gender", yaxis_title="Scans")
        st.plotly_chart(style_fig(gbar, height=320))

    def table(frame):
        out = frame[["id", "patient_name", "patient_id", "prediction", "confidence", "scan_date"]].copy()
        out["prediction"] = out["prediction"].map(stage_label)
        return out.rename(columns={
            "id": "Record", "patient_name": "Patient", "patient_id": "ID",
            "prediction": "Stage", "confidence": "Confidence", "scan_date": "Date",
        })

    cfg = {"Confidence": st.column_config.ProgressColumn("Confidence", format="%.1f%%", min_value=0, max_value=100)}

    st.markdown("#### ⚠️ Needs review")
    st.caption("Low-confidence results and Moderate stage predictions.")
    review = df[(df["confidence"] < LOW_CONFIDENCE) | (df["prediction"] == "ModerateDemented")].head(8)
    if review.empty:
        st.success("Nothing needs review right now.")
    else:
        st.dataframe(table(review), hide_index=True, column_config=cfg)

    st.markdown("#### 🕒 Recent scans")
    st.dataframe(table(df.head(8)), hide_index=True, column_config=cfg)
