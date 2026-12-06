import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.database import delete_prediction, get_predictions
from utils.ui import STAGE_META, STAGE_ORDER, page_header, severity_of, stage_color, stage_label, style_fig


def render():
    page_header(
        "Patient analysis database",
        "Prediction history",
        "Search, review and manage previous predictions. Follow a patient's stage across scans.",
    )

    df = get_predictions()
    if df.empty:
        st.info("No predictions yet. Run an analysis on the Prediction page and it will appear here.")
        return

    # ---------------- Filters ----------------
    with st.expander("🔍 Search and filters", expanded=True):
        c1, c2, c3 = st.columns(3)
        search_id = c1.text_input("Patient ID contains")
        search_name = c2.text_input("Patient name contains")
        stages = c3.multiselect(
            "Stage", STAGE_ORDER, default=STAGE_ORDER, format_func=stage_label
        )
        dates = st.date_input("Scan date range", value=())

    f = df.copy()
    if search_id:
        f = f[f["patient_id"].astype(str).str.contains(search_id, case=False, na=False, regex=False)]
    if search_name:
        f = f[f["patient_name"].astype(str).str.contains(search_name, case=False, na=False, regex=False)]
    f = f[f["prediction"].isin(stages)]
    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        f = f[(f["scan_dt"].dt.date >= dates[0]) & (f["scan_dt"].dt.date <= dates[1])]

    if f.empty:
        st.warning("No records match these filters.")
        return

    # ---------------- Metrics ----------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("👥 Patients", f["patient_id"].nunique())
    m2.metric("🧾 Scans", len(f))
    m3.metric("🟢 Non demented", int((f["prediction"] == "NonDemented").sum()))
    m4.metric("📈 Avg confidence", f"{f['confidence'].mean():.1f}%")

    tab_over, tab_time, tab_3d, tab_rec, tab_manage = st.tabs(
        ["Overview", "Patient timeline", "3D explorer", "Records", "Manage"]
    )

    # ---------------- Overview ----------------
    with tab_over:
        counts = f["prediction"].value_counts().reset_index()
        counts.columns = ["Prediction", "Count"]
        counts["Stage"] = counts["Prediction"].map(stage_label)
        colors = {stage_label(k): stage_color(k) for k in STAGE_META}

        a, b = st.columns(2)
        pie = px.pie(counts, values="Count", names="Stage", hole=0.45,
                     color="Stage", color_discrete_map=colors, title="Stage distribution")
        a.plotly_chart(style_fig(pie, height=360))

        avg = f.groupby("prediction")["confidence"].mean().reset_index()
        avg["Stage"] = avg["prediction"].map(stage_label)
        bar = px.bar(avg, x="Stage", y="confidence", text_auto=".1f",
                     color="Stage", color_discrete_map=colors,
                     title="Average confidence by stage")
        bar.update_layout(showlegend=False, yaxis_title="Confidence (%)")
        b.plotly_chart(style_fig(bar, height=360))

    # ---------------- Patient timeline ----------------
    with tab_time:
        patient = st.selectbox("Patient", sorted(f["patient_id"].astype(str).unique()))
        p = f[f["patient_id"].astype(str) == patient].sort_values("scan_dt")
        st.caption(f"{p['patient_name'].iloc[0]} - {len(p)} scan(s)")

        if len(p) < 2:
            st.info("A timeline needs at least two scans for the same patient ID.")
        else:
            p = p.assign(severity=p["prediction"].map(severity_of))
            fig = go.Figure(go.Scatter(
                x=p["scan_dt"], y=p["severity"], mode="lines+markers",
                marker=dict(size=12, color=[stage_color(x) for x in p["prediction"]]),
                line=dict(color="#5fb1ff"),
                text=[f"{stage_label(x)} ({c:.1f}%)" for x, c in zip(p["prediction"], p["confidence"])],
                hovertemplate="%{x}<br>%{text}<extra></extra>",
            ))
            fig.update_yaxes(
                tickvals=[0, 1, 2, 3],
                ticktext=["Non", "Very mild", "Mild", "Moderate"],
                range=[-0.3, 3.3], title="Stage",
            )
            fig.update_layout(title="Stage across scans")
            st.plotly_chart(style_fig(fig, height=360))

        st.dataframe(
            p[["scan_date", "prediction", "confidence"]].rename(
                columns={"scan_date": "Date", "prediction": "Prediction", "confidence": "Confidence (%)"}
            ),
            hide_index=True,
        )

    # ---------------- 3D explorer ----------------
    with tab_3d:
        st.caption("Each point is one scan. Drag to rotate, scroll to zoom, click a legend item to hide a stage.")
        fig3 = go.Figure()
        for stage in STAGE_ORDER:
            sub = f[f["prediction"] == stage]
            if sub.empty:
                continue
            fig3.add_trace(go.Scatter3d(
                x=sub["age"], y=sub["confidence"], z=[severity_of(stage)] * len(sub),
                mode="markers", name=stage_label(stage),
                marker=dict(size=6, color=stage_color(stage), opacity=0.9),
                text=[f"{n} ({i})<br>{d}" for n, i, d in
                      zip(sub["patient_name"], sub["patient_id"], sub["scan_date"])],
                hovertemplate="%{text}<br>Age %{x}<br>Confidence %{y:.1f}%<extra></extra>",
            ))
        fig3.update_layout(
            height=560,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            scene=dict(
                xaxis=dict(title="Age"),
                yaxis=dict(title="Confidence (%)"),
                zaxis=dict(title="Stage", tickvals=[0, 1, 2, 3],
                           ticktext=["Non", "Very mild", "Mild", "Moderate"]),
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig3)

    # ---------------- Records ----------------
    with tab_rec:
        show = f.drop(columns=["probabilities", "scan_dt"]).rename(columns={
            "id": "Record", "patient_id": "Patient ID", "patient_name": "Patient name",
            "age": "Age", "gender": "Gender", "prediction": "Prediction",
            "confidence": "Confidence", "scan_date": "Date",
            "model_version": "Model", "created_by": "By",
        })
        st.dataframe(
            show,
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", format="%.1f%%", min_value=0, max_value=100
                )
            },
        )
        st.download_button(
            "📥 Export to CSV",
            data=show.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
        )

    # ---------------- Manage ----------------
    with tab_manage:
        st.markdown("#### 🗑 Delete a record")
        st.caption("Deleting removes one scan record permanently.")
        labels = {
            int(r.id): f"#{r.id} - {r.patient_name} ({r.patient_id}) - {r.scan_date} - {stage_label(r.prediction)}"
            for r in f.itertuples()
        }
        record_id = st.selectbox("Record", list(labels), format_func=lambda i: labels[i])
        confirm = st.checkbox("I understand this cannot be undone")
        if st.button("Delete record", disabled=not confirm):
            delete_prediction(record_id)
            st.toast("Record deleted")
            st.rerun()
