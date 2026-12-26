"""Tests for pure validation and split logic; no model training is performed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_processing import FeatureEngineer
from src.failure_prediction import compute_classification_metrics
from src.prediction import validate_sensor_input
from src.rul_prediction import (
    cmapss_files_available,
    compute_piecewise_rul,
    split_engines_no_leakage,
)


def _sensor_payload() -> dict[str, float | str]:
    return {
        "Type": "M",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500.0,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100.0,
    }


def test_feature_engineer_adds_physical_features() -> None:
    df = pd.DataFrame([_sensor_payload()])
    result = FeatureEngineer().fit_transform(df)
    assert result.loc[0, "Temp diff [K]"] == pytest.approx(10.0)
    assert result.loc[0, "Power [W]"] == pytest.approx(6283.1853, rel=1e-5)
    assert result.loc[0, "Wear_Torque [min*Nm]"] == pytest.approx(4000.0)


def test_sensor_validation_normalizes_product_type() -> None:
    payload = _sensor_payload()
    payload["Type"] = " l "
    result = validate_sensor_input(payload)
    assert result.loc[0, "Type"] == "L"


def test_sensor_validation_rejects_out_of_range_values() -> None:
    payload = _sensor_payload()
    payload["Torque [Nm]"] = 999.0
    with pytest.raises(ValueError, match="outside valid physical bounds"):
        validate_sensor_input(payload)


def test_classification_metrics_include_confusion_matrix() -> None:
    metrics = compute_classification_metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9]), threshold=0.5
    )
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert 0.0 <= metrics["pr_auc"] <= 1.0


def test_piecewise_rul_is_capped_per_engine() -> None:
    df = pd.DataFrame({"unit_id": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})
    result = compute_piecewise_rul(df, rul_cap=2)
    assert result["RUL"].tolist() == [2.0, 1.0, 0.0, 1.0, 0.0]


def test_rul_split_keeps_engines_disjoint() -> None:
    df = pd.DataFrame(
        {
            "unit_id": np.repeat(np.arange(1, 11), 2),
            "cycle": np.tile([1, 2], 10),
            "sensor_1": np.arange(20),
        }
    )
    train, validation = split_engines_no_leakage(df, val_fraction=0.2, random_state=42)
    assert set(train["unit_id"]).isdisjoint(validation["unit_id"])


def test_missing_cmapss_files_are_reported_as_unavailable(tmp_path) -> None:
    assert not cmapss_files_available(tmp_path, "FD001")

