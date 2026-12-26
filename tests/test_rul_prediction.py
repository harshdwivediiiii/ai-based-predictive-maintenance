"""Focused tests for the saved NASA C-MAPSS RUL module."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.rul_prediction import (
    CMAPSS_COLUMNS,
    FEATURE_COLUMNS,
    MODEL_FILENAME,
    cmapss_files_available,
    evaluate_rul_predictions,
    load_cmapss_subset,
    load_rul_model,
    predict_rul,
    predict_rul_from_artifacts,
    predict_rul_from_notebook_model,
    train_and_evaluate_rul,
)
from src.rul_prediction import _normalize_trajectory


class StubRULModel:
    """Pickleable model double that records the exact inference frame."""

    def __init__(self, prediction: float = 40.0, feature_count: int = 24) -> None:
        self.prediction = prediction
        self.n_features_in_ = feature_count
        self.seen: pd.DataFrame | None = None

    def fit(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("The saved RUL model must never be fitted.")

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self.seen = features.copy()
        return np.full(len(features), self.prediction)


def _trajectory(
    engine_ids: tuple[int, ...] = (1,),
    cycles: tuple[int, ...] = (1, 2),
) -> pd.DataFrame:
    rows = []
    for engine_id in engine_ids:
        for cycle in cycles:
            rows.append(
                [engine_id, cycle]
                + [float(cycle * 100 + index) for index in range(24)]
            )
    return pd.DataFrame(rows, columns=CMAPSS_COLUMNS)


def _write_cmapss_files(
    directory,
    test_rows: list[list[float | int]],
    rul_labels: list[float | int],
) -> None:
    train_row = [1, 1] + list(range(24))
    for filename, rows in (
        ("train_FD001.txt", [train_row]),
        ("test_FD001.txt", test_rows),
    ):
        (directory / filename).write_text(
            "\n".join(" ".join(map(str, row)) for row in rows) + "\n",
            encoding="utf-8",
        )
    (directory / "RUL_FD001.txt").write_text(
        "\n".join(map(str, rul_labels)) + "\n",
        encoding="utf-8",
    )


def test_model_artifact_loading(tmp_path) -> None:
    artifact = tmp_path / MODEL_FILENAME
    joblib.dump(StubRULModel(), artifact)

    loaded = load_rul_model(tmp_path)

    assert isinstance(loaded, StubRULModel)


def test_missing_model_is_reported(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="best_rul_model.joblib"):
        load_rul_model(tmp_path)


def test_model_feature_count_is_validated(tmp_path) -> None:
    joblib.dump(StubRULModel(feature_count=23), tmp_path / MODEL_FILENAME)

    with pytest.raises(ValueError, match="expects 23 features"):
        load_rul_model(tmp_path)


def test_notebook_and_legacy_columns_normalize_without_duplicates() -> None:
    legacy = _trajectory().rename(
        columns={
            "engine_id": "unit_id",
            "setting_1": "op_setting_1",
            "setting_2": "op_setting_2",
            "setting_3": "op_setting_3",
        }
    )

    normalized = _normalize_trajectory(legacy)

    assert normalized.columns.is_unique
    assert list(normalized.columns) == CMAPSS_COLUMNS


def test_normalization_rejects_conflicting_aliases() -> None:
    trajectory = _trajectory()
    trajectory["unit_id"] = 2

    with pytest.raises(ValueError, match="Conflicting values"):
        _normalize_trajectory(trajectory)


def test_single_engine_prediction_uses_latest_observation_and_feature_order() -> None:
    trajectory = _trajectory(cycles=(3, 1, 2))
    shuffled = trajectory[trajectory.columns[::-1]]
    model = StubRULModel(prediction=42.5)

    result = predict_rul(shuffled, model)

    assert result == pytest.approx(42.5)
    assert model.seen is not None
    assert list(model.seen.columns) == FEATURE_COLUMNS
    assert model.seen.iloc[0]["sensor_1"] == pytest.approx(303.0)


def test_empty_trajectory_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        predict_rul(pd.DataFrame(columns=CMAPSS_COLUMNS), StubRULModel())


def test_multiple_engines_are_rejected() -> None:
    with pytest.raises(ValueError, match="exactly one engine"):
        predict_rul(_trajectory(engine_ids=(1, 2)), StubRULModel())


def test_missing_feature_is_rejected() -> None:
    trajectory = _trajectory().drop(columns="sensor_21")

    with pytest.raises(ValueError, match="sensor_21"):
        predict_rul(trajectory, StubRULModel())


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nan_and_infinite_features_are_rejected(value: float) -> None:
    trajectory = _trajectory()
    trajectory.loc[0, "sensor_1"] = value

    with pytest.raises(ValueError, match="missing|finite"):
        predict_rul(trajectory, StubRULModel())


@pytest.mark.parametrize("raw_prediction, expected", [(-1.0, 0.0), (200.0, 125.0)])
def test_prediction_is_clipped_to_training_cap(
    raw_prediction: float,
    expected: float,
) -> None:
    result = predict_rul(_trajectory(), StubRULModel(raw_prediction))

    assert result == expected


def test_artifact_prediction_uses_existing_model(tmp_path) -> None:
    joblib.dump(StubRULModel(17.25), tmp_path / MODEL_FILENAME)

    result = predict_rul_from_artifacts(_trajectory(), tmp_path)

    assert result == pytest.approx(17.25)


def test_notebook_prediction_returns_details(tmp_path) -> None:
    joblib.dump(StubRULModel(35.25), tmp_path / MODEL_FILENAME)

    result = predict_rul_from_notebook_model(
        _trajectory(cycles=(100, 99)),
        tmp_path,
    )

    assert result == {
        "engine_id": 1,
        "cycle": 100,
        "predicted_rul": 35.25,
        "unit": "cycles",
        "model": "Extra Trees",
    }


def test_cmapss_dataset_loading_uses_26_column_schema(tmp_path) -> None:
    _write_cmapss_files(
        tmp_path,
        test_rows=[[1, 1] + list(range(24))],
        rul_labels=[10],
    )

    train, test, labels = load_cmapss_subset(tmp_path)

    assert cmapss_files_available(tmp_path)
    assert list(train.columns) == CMAPSS_COLUMNS
    assert list(test.columns) == CMAPSS_COLUMNS
    assert len(CMAPSS_COLUMNS) == 26
    assert labels.tolist() == [10]


def test_evaluation_validates_test_engine_label_count(tmp_path) -> None:
    _write_cmapss_files(
        tmp_path,
        test_rows=[
            [1, 1] + list(range(24)),
            [2, 1] + list(range(24)),
        ],
        rul_labels=[10],
    )
    joblib.dump(StubRULModel(), tmp_path / MODEL_FILENAME)

    with pytest.raises(ValueError, match="test engines"):
        train_and_evaluate_rul(data_dir=tmp_path, models_dir=tmp_path)


def test_evaluation_metrics_are_calculated() -> None:
    metrics = evaluate_rul_predictions([1, 2, 3], [1, 3, 2])

    assert metrics["MAE"] == pytest.approx(2 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["R2"] == pytest.approx(0.0)
    assert all(isinstance(value, float) for value in metrics.values())


def test_evaluation_does_not_fit_or_overwrite_model(tmp_path) -> None:
    _write_cmapss_files(
        tmp_path,
        test_rows=[[1, 1] + list(range(24)), [2, 2] + list(range(24))],
        rul_labels=[10, 20],
    )
    artifact = tmp_path / MODEL_FILENAME
    joblib.dump(StubRULModel(200.0), artifact)
    original_bytes = artifact.read_bytes()

    summary = train_and_evaluate_rul(data_dir=tmp_path, models_dir=tmp_path)

    assert summary is not None
    assert summary["test_engines"] == 2
    assert summary["test_metrics"]["MAE"] == pytest.approx(110.0)
    assert artifact.read_bytes() == original_bytes
    saved_summary = json.loads(
        (tmp_path / "rul_module_test_metrics.json").read_text(encoding="utf-8")
    )
    assert saved_summary == summary
