import re
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.analysis import analyze_image, load_image
from utils.database import save_prediction
from utils.samples import UPLOAD_TYPES, list_samples
from utils.ui import STAGE_META, STAGE_ORDER, page_header, stage_color, stage_label, style_fig
from utils.validation import check_mri_image

MAX_IMAGES = 60
LOW_CONFIDENCE = 70.0


def _safe_id(name):
    stem = name.rsplit(".", 1)[0]
    return re.sub(r"[^A-Za-z0-9_-]", "_", stem)[:40] or "scan"


def render(predictor, username):
    page_header(
        "Batch analysis",
        "Analyze many scans at once",
        "Upload several MRI images and get one summary table you can export or save to history.",
    )

    mode = st.radio("Images", ["Upload images", "Use all sample scans"], horizontal=True)
    items = []
    if mode == "Upload images":
        files = st.file_uploader("MRI images", type=UPLOAD_TYPES, accept_multiple_files=True)
        items = [{"name": f.name, "bytes": f.getvalue(), "true": None} for f in (files or [])]
    else:
        samples = list_samples()
        if not samples:
            st.info("No sample scans found. Check that dataset/test exists, or run:  python make_samples.py")
        items = [{"name": n, "bytes": p.read_bytes(), "true": t} for n, (p, t) in samples.items()]

    if len(items) > MAX_IMAGES:
        st.warning(f"Only the first {MAX_IMAGES} images will be analyzed.")
        items = items[:MAX_IMAGES]
    if items:
        st.caption(f"{len(items)} image(s) ready.")

    if st.button("▶ Run batch analysis", disabled=not items):
        rows = []
        progress = st.progress(0.0, text="Starting...")
        for i, item in enumerate(items, start=1):
            progress.progress(i / len(items), text=f"Analyzing {i}/{len(items)}: {item['name']}")
            try:
                image = load_image(item["bytes"])
            except Exception:
                rows.append({"File": item["name"], "Prediction": "Unreadable file"})
                continue
            looks_mri, _ = check_mri_image(image)
            res = analyze_image(predictor, None, image, with_cam=False)
            row = {
                "File": item["name"],
                "Prediction": res["prediction"],
                "Confidence": round(res["confidence"], 1),
                "Severity": round(res["severity"], 2),
                "Looks like MRI": looks_mri,
                "Needs review": (res["confidence"] < LOW_CONFIDENCE) or (not looks_mri),
            }
            for c in STAGE_ORDER:
                row[stage_label(c)] = res["prob_pct"].get(c, 0.0)
            if item["true"]:
                row["True class"] = item["true"]
                row["Correct"] = item["true"] == res["prediction"]
            rows.append(row)
        progress.empty()
        st.session_state["batch"] = pd.DataFrame(rows)
        st.session_state["batch_saved"] = False

    df = st.session_state.get("batch")
    if df is None:
        return
    _show(df, username)


def _show(df, username):
    ok = df[df["Prediction"].isin(STAGE_META)]
    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Images analyzed", len(ok))
    m2.metric("Average confidence", f"{ok['Confidence'].mean():.1f}%" if len(ok) else "-")
    m3.metric("Need review", int(ok["Needs review"].sum()) if len(ok) else 0)
    if "Correct" in ok:
        m4.metric("Accuracy on this batch", f"{ok['Correct'].mean() * 100:.1f}%")
    else:
        m4.metric("Unreadable files", len(df) - len(ok))

    if len(ok):
        counts = ok["Prediction"].value_counts().reset_index()
        counts.columns = ["Prediction", "Count"]
        counts["Stage"] = counts["Prediction"].map(stage_label)
        fig = px.bar(counts, x="Stage", y="Count", color="Stage", text="Count",
                     color_discrete_map={stage_label(k): stage_color(k) for k in STAGE_META},
                     title="Predicted stages in this batch")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, height=320))

    show = df.copy()
    show["Prediction"] = show["Prediction"].map(lambda p: stage_label(p) if p in STAGE_META else p)
    config = {"Confidence": st.column_config.ProgressColumn("Confidence", format="%.1f%%", min_value=0, max_value=100)}
    st.dataframe(show, hide_index=True, column_config=config)

    st.download_button(
        "📥 Export results (CSV)",
        data=show.to_csv(index=False).encode("utf-8"),
        file_name="batch_results.csv",
        mime="text/csv",
    )

    with st.expander("💾 Save these results to patient history"):
        st.caption("Each image becomes one record. The file name is used as patient name and ID. "
                   "Age and gender below are applied to every record.")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age for all records", 1, 120, 60)
        gender = c2.selectbox("Gender for all records", ["Male", "Female", "Other"])
        already = st.session_state.get("batch_saved", False)
        if st.button("Save all to history", disabled=already or len(ok) == 0):
            stamp = datetime.now().strftime("%d-%m-%Y %H:%M")
            for _, row in ok.iterrows():
                probs = {c: float(row[stage_label(c)]) for c in STAGE_ORDER}
                save_prediction(
                    patient_id=_safe_id(row["File"]), patient_name=row["File"], age=int(age),
                    gender=gender, prediction=row["Prediction"], confidence=float(row["Confidence"]),
                    scan_date=stamp, probabilities=probs, created_by=username,
                )
            st.session_state["batch_saved"] = True
            st.toast(f"Saved {len(ok)} records")
            st.rerun()
        if already:
            st.success("These results are already saved to history.")
