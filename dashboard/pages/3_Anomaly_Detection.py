"""Unsupervised anomaly detector diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from dashboard.components.common import existing_figures, read_json

from src.config import FIGURES_DIR, MODELS_DIR

st.set_page_config(page_title="Anomaly Detection", page_icon="🔎", layout="wide")
st.title("Anomaly Detection")
st.caption("Isolation Forest, Local Outlier Factor, and One-Class SVM are trained without failure labels.")

metrics = read_json(MODELS_DIR / "anomaly_metrics.json")
if not isinstance(metrics, dict):
    st.warning("No anomaly report found. Run `python main.py anomaly` after preprocessing.")
else:
    st.warning("Overlap with AI4I failure labels is a proxy diagnostic, not ground-truth anomaly validation.")
    st.json(metrics)

figures = existing_figures(
    FIGURES_DIR,
    ["12_anomaly_pca_comparison.png", "13_anomaly_score_distribution.png"],
)
for figure in figures:
    st.image(str(figure), caption=figure.stem, use_container_width=True)
