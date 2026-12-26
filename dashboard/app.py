"""Overview page for the predictive maintenance dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from dashboard.components.common import read_json
from src.config import AI4I_RAW_PATH, CMAPSS_DIR, MODELS_DIR

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")

st.title("AI-Based Predictive Maintenance")
st.caption("Evidence-based monitoring for AI4I failure risk and NASA C-MAPSS RUL.")
st.info(
    "This dashboard reads local datasets and saved model artifacts. It does not "
    "simulate live sensor streams or fabricate predictions."
)

cmapss_files = [
    CMAPSS_DIR / "train_FD001.txt",
    CMAPSS_DIR / "test_FD001.txt",
    CMAPSS_DIR / "RUL_FD001.txt",
]
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("AI4I dataset", "Available" if AI4I_RAW_PATH.exists() else "Missing")
with col2:
    st.metric("C-MAPSS FD001", "Available" if all(path.exists() for path in cmapss_files) else "Optional")
with col3:
    st.metric(
        "Failure model",
        "Available" if (MODELS_DIR / "best_failure_model.joblib").exists() else "Train required",
    )

st.subheader("Workflow")
st.markdown(
    "Use the pages in the sidebar to inspect the AI4I dataset, score a manually "
    "provided machine reading, review unsupervised anomaly diagnostics, upload a "
    "C-MAPSS trajectory for RUL, and compare saved evaluation reports."
)

summary = read_json(MODELS_DIR / "dataset_summary.json")
if isinstance(summary, dict):
    st.subheader("Dataset summary")
    st.dataframe(
        {
            "Rows": [summary.get("n_rows")],
            "Columns": [summary.get("n_cols")],
            "Missing values": [summary.get("total_missing")],
            "Exact duplicates": [summary.get("exact_duplicates")],
        },
        hide_index=True,
        use_container_width=True,
    )
else:
    st.warning("Run the preprocessing workflow to create dataset summary artifacts.")
