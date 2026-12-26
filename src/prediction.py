"""Unified backend prediction service and rule-based maintenance recommendations.

Clearly separates:
- ML model outputs (`source = "ml_model"`): failure probability, class label, ANN
  probability, anomaly detection flags/scores, and RUL estimate (only when a real
  C-MAPSS RUL model exists).
- Rule-based recommendations (`source = "rule_based"`): transparent engineering
  heuristics triggered by ML outputs and physical sensor readings.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODELS_DIR,
    PREDICTION_HISTORY_PATH,
    RAW_INPUT_FEATURES,
    SENSOR_VALID_BOUNDS,
    VALID_PRODUCT_TYPES,
)
from src.rul_prediction import load_rul_model, predict_rul


def validate_sensor_input(payload: dict[str, Any]) -> pd.DataFrame:
    """Validate manual/API sensor input and return a 1-row DataFrame.

    Raises ValueError with clear human-readable diagnostics on invalid inputs.
    """
    if not isinstance(payload, dict):
        raise ValueError("Sensor input must be provided as a dictionary.")

    missing = [col for col in RAW_INPUT_FEATURES if col not in payload]
    if missing:
        raise ValueError(f"Missing required sensor fields: {missing}")

    product_type = str(payload["Type"]).strip().upper()
    if product_type not in VALID_PRODUCT_TYPES:
        raise ValueError(
            f"Invalid product Type '{payload['Type']}'. Expected one of {VALID_PRODUCT_TYPES}."
        )

    cleaned: dict[str, Any] = {"Type": product_type}
    for col in RAW_INPUT_FEATURES:
        if col == "Type":
            continue
        raw_val = payload[col]
        if isinstance(raw_val, bool):
            raise ValueError(f"Field '{col}' must be numeric, not boolean.")
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be numeric; got {raw_val!r}.") from exc

        if math.isnan(num_val) or math.isinf(num_val):
            raise ValueError(f"Field '{col}' must be a finite number; got {raw_val!r}.")

        low, high = SENSOR_VALID_BOUNDS[col]
        if num_val < low or num_val > high:
            raise ValueError(
                f"Field '{col}' value {num_val} is outside valid physical bounds [{low}, {high}]."
            )
        cleaned[col] = num_val

    return pd.DataFrame([cleaned], columns=RAW_INPUT_FEATURES)


def generate_maintenance_recommendations(
    sensor_values: dict[str, Any],
    failure_probability: float,
    failure_predicted: bool,
    anomaly_detected: bool,
    anomaly_count: int = 0,
    rul_estimate: float | None = None,
) -> list[dict[str, str]]:
    """Generate transparent RULE-BASED maintenance recommendations.

    These are deterministic engineering rules — NOT machine-learning predictions.
    """
    recs: list[dict[str, str]] = []

    air_t = float(sensor_values["Air temperature [K]"])
    proc_t = float(sensor_values["Process temperature [K]"])
    temp_diff = proc_t - air_t
    rpm = float(sensor_values["Rotational speed [rpm]"])
    torque = float(sensor_values["Torque [Nm]"])
    wear = float(sensor_values["Tool wear [min]"])
    power_w = torque * rpm * (2.0 * math.pi / 60.0)
    wear_torque = wear * torque
    ptype = str(sensor_values["Type"]).upper()

    # 1. ML-triggered priority alert (explicitly rule-based response to ML score)
    if failure_probability >= 0.70:
        recs.append(
            {
                "priority": "CRITICAL",
                "category": "Failure Risk",
                "source": "rule_based",
                "trigger": f"ML failure probability = {failure_probability:.1%} (>= 70%)",
                "action": "Prioritize immediate maintenance inspection before continuing production.",
            }
        )
    elif failure_predicted or failure_probability >= 0.35:
        recs.append(
            {
                "priority": "HIGH",
                "category": "Failure Risk",
                "source": "rule_based",
                "trigger": f"ML prediction flagged Failure Risk ({failure_probability:.1%})",
                "action": "Schedule targeted inspection during the next planned maintenance window.",
            }
        )

    # 2. Anomaly-triggered rule
    if anomaly_detected:
        recs.append(
            {
                "priority": "MEDIUM" if not failure_predicted else "HIGH",
                "category": "Operating Anomaly",
                "source": "rule_based",
                "trigger": f"Abnormal sensor pattern flagged by {anomaly_count} anomaly detector(s)",
                "action": "Investigate unusual operating conditions and verify sensor calibration.",
            }
        )

    # 3. Tool wear rule
    if wear >= 200:
        recs.append(
            {
                "priority": "HIGH",
                "category": "Tool Wear",
                "source": "rule_based",
                "trigger": f"Tool wear = {wear:.0f} min (>= 200 min)",
                "action": "Schedule tool inspection or replacement to prevent tool-wear failure (TWF).",
            }
        )
    elif wear >= 160:
        recs.append(
            {
                "priority": "MEDIUM",
                "category": "Tool Wear",
                "source": "rule_based",
                "trigger": f"Tool wear = {wear:.0f} min (approaching 200 min)",
                "action": "Monitor cutting tool closely and prepare a replacement unit.",
            }
        )

    # 4. Motor torque & rotational speed rule
    if torque >= 55 or rpm < 1300 or rpm > 2400:
        recs.append(
            {
                "priority": "HIGH" if torque >= 60 else "MEDIUM",
                "category": "Motor / Drive Load",
                "source": "rule_based",
                "trigger": f"Torque = {torque:.1f} Nm, Speed = {rpm:.0f} rpm",
                "action": "Inspect the motor, spindle bearings, and load settings for abnormal stress.",
            }
        )

    # 5. Mechanical power rule (mirrors AI4I power failure band: <3500W or >9000W)
    if power_w < 3500 or power_w > 9000:
        recs.append(
            {
                "priority": "HIGH",
                "category": "Power Envelope",
                "source": "rule_based",
                "trigger": f"Computed mechanical power = {power_w:.0f} W (outside 3,500–9,000 W)",
                "action": "Check power supply stability, drive torque limits, and cutting resistance.",
            }
        )

    # 6. Heat dissipation rule
    if temp_diff < 8.6 and rpm < 1380:
        recs.append(
            {
                "priority": "HIGH",
                "category": "Thermal / Cooling",
                "source": "rule_based",
                "trigger": f"Temp diff = {temp_diff:.1f} K (< 8.6 K) at {rpm:.0f} rpm (< 1380)",
                "action": "Check coolant flow, ventilation, and thermal dissipation components.",
            }
        )
    elif temp_diff < 8.6:
        recs.append(
            {
                "priority": "MEDIUM",
                "category": "Thermal / Cooling",
                "source": "rule_based",
                "trigger": f"Low process-air temperature gap ({temp_diff:.1f} K)",
                "action": "Monitor ambient/process cooling performance.",
            }
        )

    # 7. Overstrain proxy rule (product-type aware thresholds)
    overstrain_limits = {"L": 11000, "M": 12000, "H": 13000}
    limit = overstrain_limits.get(ptype, 11000)
    if wear_torque >= limit:
        recs.append(
            {
                "priority": "HIGH",
                "category": "Overstrain Risk",
                "source": "rule_based",
                "trigger": f"Tool wear × Torque = {wear_torque:,.0f} min·Nm (>= {limit:,} for Type {ptype})",
                "action": "Reduce cutting load immediately and inspect tool/holder for overstrain damage.",
            }
        )

    # 8. Optional RUL rule (only if a genuine C-MAPSS RUL estimate is provided)
    if rul_estimate is not None:
        if rul_estimate <= 25:
            recs.append(
                {
                    "priority": "CRITICAL",
                    "category": "Remaining Useful Life",
                    "source": "rule_based",
                    "trigger": f"Estimated RUL = {rul_estimate:.1f} cycles (<= 25)",
                    "action": "Plan immediate component overhaul before end-of-life.",
                }
            )
        elif rul_estimate <= 60:
            recs.append(
                {
                    "priority": "MEDIUM",
                    "category": "Remaining Useful Life",
                    "source": "rule_based",
                    "trigger": f"Estimated RUL = {rul_estimate:.1f} cycles (<= 60)",
                    "action": "Reserve replacement parts and schedule preventative maintenance.",
                }
            )

    if not recs:
        recs.append(
            {
                "priority": "LOW",
                "category": "Routine Operation",
                "source": "rule_based",
                "trigger": "All sensor readings and ML scores are within normal operating margins",
                "action": "Continue standard condition monitoring schedule.",
            }
        )

    priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    recs.sort(key=lambda r: priority_order.get(r["priority"], 99))
    return recs


class PredictiveMaintenanceSystem:
    """Loads saved ML artifacts and serves unified real-time predictions."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.failure_bundle: dict[str, Any] | None = None
        self.failure_mode_models: dict[str, dict[str, Any]] = {}
        self.ann_model: Any = None
        self.ann_preprocessor: Any = None
        self.ann_threshold: float = 0.5
        self.anomaly_models: dict[str, Any] = {}
        self.rul_model: Any = None
        self.rul_preprocessor: dict[str, Any] | None = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        best_path = self.models_dir / "best_failure_model.joblib"
        if not best_path.exists():
            raise FileNotFoundError(
                f"Trained failure prediction model not found at {best_path}. "
                "Run `python -m src.failure_prediction` first."
            )
        self.failure_bundle = joblib.load(best_path)
        mode_path = self.models_dir / "failure_mode_models.joblib"
        if mode_path.exists():
            self.failure_mode_models = joblib.load(mode_path)

        # Optional ANN model (Module D)
        ann_path = self.models_dir / "ann_model.keras"
        ann_prep_path = self.models_dir / "ann_preprocessor.joblib"
        ann_metrics_path = self.models_dir / "ann_metrics.json"
        if ann_path.exists() and ann_prep_path.exists():
            import json
            from tensorflow import keras

            self.ann_model = keras.models.load_model(ann_path)
            self.ann_preprocessor = joblib.load(ann_prep_path)
            if ann_metrics_path.exists():
                with open(ann_metrics_path, encoding="utf-8") as f:
                    self.ann_threshold = float(json.load(f).get("threshold", 0.5))

        # Anomaly detectors (Module B)
        for label, fname in [
            ("Isolation Forest", "anomaly_isolation_forest.joblib"),
            ("Local Outlier Factor", "anomaly_local_outlier_factor.joblib"),
            ("One-Class SVM", "anomaly_one_class_svm.joblib"),
        ]:
            fpath = self.models_dir / fname
            if fpath.exists():
                self.anomaly_models[label] = joblib.load(fpath)

        # Optional genuine NASA C-MAPSS RUL model (Module C)
        rul_path = self.models_dir / "best_rul_model.joblib"
        if rul_path.exists():
            self.rul_model = load_rul_model(self.models_dir)

    @property
    def rul_available(self) -> bool:
        return self.rul_model is not None

    def predict_rul(self, trajectory: pd.DataFrame) -> float:
        """Estimate RUL for a C-MAPSS trajectory with the saved RUL pipeline."""
        if not self.rul_available:
            raise FileNotFoundError(
                "A trained NASA C-MAPSS RUL model is not available."
            )
        return predict_rul(trajectory, self.rul_model, self.rul_preprocessor)

    def predict(
        self,
        sensor_input: dict[str, Any],
        log_history: bool = False,
        history_path: Path = PREDICTION_HISTORY_PATH,
        rul_trajectory: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Run full predictive maintenance inference on a single sensor reading."""
        X_df = validate_sensor_input(sensor_input)
        clean_sensors = X_df.iloc[0].to_dict()

        # 1. Supervised failure prediction (best CV-selected model)
        pipeline = self.failure_bundle["pipeline"]
        threshold = float(self.failure_bundle["threshold"])
        failure_prob = float(pipeline.predict_proba(X_df)[0, 1])
        failure_pred = bool(failure_prob >= threshold)

        failure_modes = {}
        for mode, bundle in self.failure_mode_models.items():
            mode_prob = float(bundle["pipeline"].predict_proba(X_df)[0, 1])
            mode_threshold = float(bundle["threshold"])
            failure_modes[mode] = {
                "probability": round(mode_prob, 4),
                "predicted": bool(mode_prob >= mode_threshold),
                "threshold": round(mode_threshold, 4),
            }

        # 2. ANN failure prediction (if available)
        ann_prob: float | None = None
        ann_pred: bool | None = None
        if self.ann_model is not None and self.ann_preprocessor is not None:
            X_ann = self.ann_preprocessor.transform(X_df).astype(np.float32)
            ann_prob = float(self.ann_model.predict(X_ann, verbose=0).ravel()[0])
            ann_pred = bool(ann_prob >= self.ann_threshold)

        # 3. Unsupervised anomaly detection consensus
        anomaly_details: dict[str, dict[str, Any]] = {}
        anomaly_votes = 0
        for name, model in self.anomaly_models.items():
            raw_flag = int(model.predict(X_df)[0])  # -1 = anomaly, +1 = normal
            score = float(model.decision_function(X_df)[0])
            is_anom = raw_flag == -1
            if is_anom:
                anomaly_votes += 1
            anomaly_details[name] = {
                "is_anomaly": is_anom,
                "status": "Anomaly" if is_anom else "Normal",
                "normality_score": round(score, 4),
            }

        # Flag overall anomaly if at least 2 of 3 detectors agree (or 1 if fewer loaded)
        vote_threshold = 2 if len(self.anomaly_models) >= 2 else 1
        anomaly_detected = anomaly_votes >= vote_threshold if self.anomaly_models else False

        # 4. Overall health status summary
        if failure_prob >= 0.70:
            health_status = "Critical"
        elif failure_pred or anomaly_detected:
            health_status = "Warning"
        else:
            health_status = "Healthy"

        # 5. RUL module status (never fabricated!)
        rul_estimate = None
        if rul_trajectory is not None:
            rul_estimate = self.predict_rul(rul_trajectory)

        rul_info: dict[str, Any] = {
            "available": self.rul_available,
            "estimate_cycles": round(rul_estimate, 2) if rul_estimate is not None else None,
            "message": (
                "Estimate generated from the supplied NASA C-MAPSS trajectory."
                if rul_estimate is not None
                else (
                    "Upload a NASA C-MAPSS trajectory to estimate RUL. AI4I 2020 has no "
                    "true RUL labels."
                )
            ),
        }

        # 6. Rule-based maintenance recommendations (separate from ML predictions)
        recommendations = generate_maintenance_recommendations(
            sensor_values=clean_sensors,
            failure_probability=failure_prob,
            failure_predicted=failure_pred,
            anomaly_detected=anomaly_detected,
            anomaly_count=anomaly_votes,
            rul_estimate=rul_info["estimate_cycles"],
        )

        # Computed physical indicators for UI display
        power_w = (
            clean_sensors["Torque [Nm]"]
            * clean_sensors["Rotational speed [rpm]"]
            * (2.0 * math.pi / 60.0)
        )
        derived = {
            "Temp diff [K]": round(
                clean_sensors["Process temperature [K]"] - clean_sensors["Air temperature [K]"], 2
            ),
            "Power [W]": round(power_w, 1),
            "Wear_Torque [min*Nm]": round(
                clean_sensors["Tool wear [min]"] * clean_sensors["Torque [Nm]"], 1
            ),
        }

        result: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "inputs": clean_sensors,
            "derived_features": derived,
            "health_status": health_status,
            "ml_prediction": {
                "source": "ml_model",
                "model_name": self.failure_bundle["model_name"],
                "label": "Failure Risk" if failure_pred else "Normal",
                "is_failure_risk": failure_pred,
                "failure_probability": round(failure_prob, 4),
                "threshold": round(threshold, 4),
                "failure_modes": failure_modes,
            },
            "ann_prediction": (
                {
                    "source": "ml_model",
                    "model_name": "ANN (Keras MLP)",
                    "label": "Failure Risk" if ann_pred else "Normal",
                    "is_failure_risk": ann_pred,
                    "failure_probability": round(ann_prob, 4),
                    "threshold": round(self.ann_threshold, 4),
                }
                if ann_prob is not None
                else None
            ),
            "anomaly_detection": {
                "source": "ml_model_unsupervised",
                "overall_status": "Anomaly Detected" if anomaly_detected else "Normal",
                "is_anomaly": anomaly_detected,
                "votes": anomaly_votes,
                "total_detectors": len(self.anomaly_models),
                "detectors": anomaly_details,
            },
            "rul": rul_info,
            "recommendations": recommendations,
        }

        if log_history:
            self.append_prediction_history(result, history_path=history_path)
        return result

    @staticmethod
    def append_prediction_history(
        result: dict[str, Any], history_path: Path = PREDICTION_HISTORY_PATH
    ) -> None:
        """Append a real user prediction to CSV history (no fabricated entries)."""
        history_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp_utc": result["timestamp_utc"],
            "Type": result["inputs"]["Type"],
            "Air temperature [K]": result["inputs"]["Air temperature [K]"],
            "Process temperature [K]": result["inputs"]["Process temperature [K]"],
            "Rotational speed [rpm]": result["inputs"]["Rotational speed [rpm]"],
            "Torque [Nm]": result["inputs"]["Torque [Nm]"],
            "Tool wear [min]": result["inputs"]["Tool wear [min]"],
            "health_status": result["health_status"],
            "failure_label": result["ml_prediction"]["label"],
            "failure_probability": result["ml_prediction"]["failure_probability"],
            "ann_probability": (
                result["ann_prediction"]["failure_probability"]
                if result["ann_prediction"]
                else ""
            ),
            "anomaly_status": result["anomaly_detection"]["overall_status"],
            "anomaly_votes": f"{result['anomaly_detection']['votes']}/{result['anomaly_detection']['total_detectors']}",
            "model_name": result["ml_prediction"]["model_name"],
        }
        write_header = not history_path.exists()
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def predict_machine_health(
    sensor_input: dict[str, Any],
    models_dir: Path = MODELS_DIR,
    log_history: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper returning a single prediction dictionary."""
    system = PredictiveMaintenanceSystem(models_dir=models_dir)
    return system.predict(sensor_input, log_history=log_history)
