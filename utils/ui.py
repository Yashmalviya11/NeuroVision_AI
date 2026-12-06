"""Shared UI helpers, class metadata and plotting style."""
from html import escape
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

# Alphabetical order = the order torchvision's ImageFolder assigns class indices.
CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]

STAGE_META = {
    "NonDemented":      {"label": "Non Demented",       "severity": 0, "color": "#22c55e"},
    "VeryMildDemented": {"label": "Very Mild Demented", "severity": 1, "color": "#eab308"},
    "MildDemented":     {"label": "Mild Demented",      "severity": 2, "color": "#f97316"},
    "ModerateDemented": {"label": "Moderate Demented",  "severity": 3, "color": "#ef4444"},
}
STAGE_ORDER = sorted(STAGE_META, key=lambda k: STAGE_META[k]["severity"])


def stage_label(name):
    return STAGE_META.get(name, {}).get("label", str(name))


def stage_color(name):
    return STAGE_META.get(name, {}).get("color", "#94a3b8")


def severity_of(name):
    return STAGE_META.get(name, {}).get("severity", 0)


def severity_index(prob_pct_by_class):
    """Probability-weighted severity on a 0 (healthy) to 3 (moderate) scale."""
    return sum(
        (prob_pct_by_class.get(c, 0.0) / 100.0) * STAGE_META[c]["severity"]
        for c in STAGE_META
    )


def stage_badge(name):
    color = stage_color(name)
    return (
        f'<span class="badge" style="background:{color}22;color:{color};'
        f'border:1px solid {color}66">{escape(stage_label(name))}</span>'
    )


def load_css():
    css_path = ROOT / "assets" / "style.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def page_header(label, title, subtitle=""):
    # Static, developer-written strings only (never pass user input here).
    st.markdown(
        f'<div class="page-label">{label}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.08)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.08)")
    if height:
        fig.update_layout(height=height)
    return fig
