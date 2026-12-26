"""Manual AI4I sensor scoring with the saved failure pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from dashboard.components.common import read_json

from src.config import MODELS_DIR
from src.prediction import PredictiveMaintenanceSystem

st.set_page_config(page_title="Failure Prediction", page_icon="🚨", layout="wide")
st.title("Machine Failure Prediction")
st.caption("Provide one observed AI4I-compatible machine reading; this page does not create a live stream.")

with st.form("sensor_input"):
    product_type = st.selectbox("Product type", ["L", "M", "H"])
    col1, col2, col3 = st.columns(3)
    with col1:
        air_temp = st.number_input("Air temperature [K]", value=300.0)
        process_temp = st.number_input("Process temperature [K]", value=310.0)
    with col2:
        speed = st.number_input("Rotational speed [rpm]", value=1500.0)
        torque = st.number_input("Torque [Nm]", value=40.0)
    with col3:
        wear = st.number_input("Tool wear [min]", value=100.0)
    submitted = st.form_submit_button("Score reading")

if submitted:
    payload = {
        "Type": product_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }
    try:
        result = PredictiveMaintenanceSystem().predict(payload)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
    else:
        ml = result["ml_prediction"]
        anomaly = result["anomaly_detection"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Health status", result["health_status"])
        c2.metric("Failure probability", f"{ml['failure_probability']:.1%}")
        c3.metric("Anomaly consensus", f"{anomaly['votes']}/{anomaly['total_detectors']}")
        st.subheader("Model output")
        st.json(result)

metrics = read_json(MODELS_DIR / "final_test_metrics.json")
if metrics:
    st.subheader("Saved held-out evaluation")
    st.json(metrics)
