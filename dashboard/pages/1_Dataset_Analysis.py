"""AI4I dataset overview and saved exploratory figures."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from dashboard.components.common import existing_figures, read_json

from src.config import AI4I_RAW_PATH, FIGURES_DIR, MODELS_DIR
from src.data_processing import inspect_dataset, load_ai4i_dataset

st.set_page_config(page_title="Dataset Analysis", page_icon="📊", layout="wide")
st.title("Dataset Analysis")
st.caption("AI4I 2020 is used for failure classification, EDA, and anomaly diagnostics.")

if not AI4I_RAW_PATH.exists():
    st.error(f"AI4I dataset not found at {AI4I_RAW_PATH}.")
    st.stop()

df = load_ai4i_dataset()
summary = inspect_dataset(df)
left, right = st.columns(2)
with left:
    st.metric("Rows", summary["n_rows"])
    st.metric("Exact duplicates", summary["exact_duplicates"])
with right:
    st.metric("Failure rate", f"{summary['target_percentages'].get('1', 0):.2f}%")
    st.metric("Missing values", summary["total_missing"])

st.subheader("Quality summary")
st.json(summary)

failure_by_type = (
    df.groupby("Type", as_index=False)["Machine failure"].mean()
    .rename(columns={"Machine failure": "failure_rate"})
)
st.subheader("Interactive failure rate by product type")
st.plotly_chart(
    px.bar(failure_by_type, x="Type", y="failure_rate", range_y=[0, 1]),
    use_container_width=True,
)

st.subheader("Saved EDA figures")
figure_names = [
    "01_target_and_failure_modes.png",
    "02_sensor_distributions.png",
    "03_sensor_boxplots_outliers.png",
    "04_correlation_heatmap.png",
    "05_failure_mode_relationships.png",
    "06_failure_rate_by_type.png",
]
figures = existing_figures(FIGURES_DIR, figure_names)
if not figures:
    st.info("No EDA figures found. Run `python main.py eda` to generate them.")
else:
    for figure in figures:
        st.image(str(figure), caption=figure.stem, use_container_width=True)

if read_json(MODELS_DIR / "dataset_summary.json") is None:
    st.caption("The summary above is computed from the raw file; no artifact was found yet.")
