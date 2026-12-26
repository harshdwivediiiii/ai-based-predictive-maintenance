"""Saved model comparison and feature-importance reports."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from dashboard.components.common import existing_figures, read_json

from src.config import FIGURES_DIR, MODELS_DIR

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")
st.title("Model Performance")
st.caption("Reports are shown only when produced by the local training workflows.")

reports = {
    "Classical failure models": "final_test_metrics.json",
    "Failure-mode models": "failure_mode_metrics.json",
    "ANN failure model": "ann_metrics.json",
    "Anomaly diagnostics": "anomaly_metrics.json",
    "C-MAPSS RUL models": "rul_module_test_metrics.json",
}
for title, filename in reports.items():
    report = read_json(MODELS_DIR / filename)
    with st.expander(title, expanded=title == "Classical failure models"):
        if report is None:
            st.info(f"No {filename} artifact found.")
        else:
            st.json(report)

figures = existing_figures(
    FIGURES_DIR,
    [
        "07_model_cv_comparison.png",
        "08_roc_pr_curves.png",
        "09_best_model_confusion_matrix.png",
        "10_threshold_tuning.png",
        "11_feature_importance.png",
        "14_ann_training_curves.png",
        "15_all_models_test_comparison.png",
    ],
)
for figure in figures:
    st.image(str(figure), caption=figure.stem, use_container_width=True)
