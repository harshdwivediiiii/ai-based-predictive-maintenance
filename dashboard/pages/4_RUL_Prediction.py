"""NASA C-MAPSS FD001 RUL scoring page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from dashboard.components.common import existing_figures, read_json

from src.config import FIGURES_DIR, MODELS_DIR
from src.rul_prediction import CMAPSS_COLUMNS, predict_rul_from_artifacts

st.set_page_config(page_title="RUL Prediction", page_icon="⏳", layout="wide")
st.title("Remaining Useful Life")
st.caption("RUL is estimated only from NASA C-MAPSS trajectories with genuine lifecycle labels during training.")
st.info("Upload a whitespace-delimited trajectory for one engine using the standard FD001 column order, without a header.")

metrics = read_json(MODELS_DIR / "rul_module_test_metrics.json")
if isinstance(metrics, dict):
    st.subheader("Saved C-MAPSS evaluation")
    st.json(metrics)
else:
    st.warning("No C-MAPSS model artifact found. The RUL workflow will skip until FD001 files are supplied.")

uploaded = st.file_uploader("C-MAPSS trajectory", type=["txt", "csv"])
if uploaded is not None:
    try:
        trajectory = pd.read_csv(uploaded, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
        if trajectory["engine_id"].nunique() != 1:
            raise ValueError("Upload one engine trajectory at a time.")
        estimate = predict_rul_from_artifacts(trajectory)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
    else:
        st.metric("Estimated RUL", f"{estimate:.1f} cycles")
        sensor = st.selectbox("Trajectory sensor", [column for column in CMAPSS_COLUMNS if column.startswith("sensor_")])
        st.plotly_chart(
            px.line(trajectory.sort_values("cycle"), x="cycle", y=sensor),
            use_container_width=True,
        )

for figure in existing_figures(
    FIGURES_DIR,
    [
        "16_rul_actual_vs_predicted.png",
        "17_rul_error_analysis.png",
        "18_engine_degradation_curves.png",
        "19_sensor_degradation_trends.png",
    ],
):
    st.image(str(figure), caption=figure.stem, use_container_width=True)
