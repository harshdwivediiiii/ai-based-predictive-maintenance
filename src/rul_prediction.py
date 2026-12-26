"""NASA C-MAPSS FD001 Remaining Useful Life inference.

The module uses the already-trained Extra Trees artifact saved by the model
training notebook. It does not train, retrain, or replace that model.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import CMAPSS_DIR, FIGURES_DIR, MODELS_DIR


CMAPSS_COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{index}" for index in range(1, 4)]
    + [f"sensor_{index}" for index in range(1, 22)]
)

FEATURE_COLUMNS = (
    [f"setting_{index}" for index in range(1, 4)]
    + [f"sensor_{index}" for index in range(1, 22)]
)

DEFAULT_RUL_CAP = 125
MODEL_FILENAME = "best_rul_model.joblib"
MODEL_PATH = MODELS_DIR / MODEL_FILENAME

_COLUMN_ALIASES = {
    "unit_id": "engine_id",
    "op_setting_1": "setting_1",
    "op_setting_2": "setting_2",
    "op_setting_3": "setting_3",
}


def cmapss_files_available(
    data_dir: Path = CMAPSS_DIR,
    subset: str = "FD001",
) -> bool:
    """Return whether the train, test, and RUL files for ``subset`` exist."""

    directory = Path(data_dir)
    return all(
        (directory / filename).is_file()
        for filename in (
            f"train_{subset}.txt",
            f"test_{subset}.txt",
            f"RUL_{subset}.txt",
        )
    )


def load_cmapss_subset(
    data_dir: Path = CMAPSS_DIR,
    subset: str = "FD001",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load C-MAPSS train/test trajectories and test RUL labels."""

    directory = Path(data_dir)
    if not cmapss_files_available(directory, subset):
        raise FileNotFoundError(
            f"NASA C-MAPSS {subset} files are missing from {directory}."
        )

    read_options = {"sep": r"\s+", "header": None, "names": CMAPSS_COLUMNS}
    train_df = pd.read_csv(directory / f"train_{subset}.txt", **read_options)
    test_df = pd.read_csv(directory / f"test_{subset}.txt", **read_options)
    rul_df = pd.read_csv(
        directory / f"RUL_{subset}.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"],
    )
    return train_df, test_df, rul_df["RUL"]


def _normalize_trajectory(trajectory: pd.DataFrame) -> pd.DataFrame:
    """Normalize notebook and legacy C-MAPSS column names safely."""

    if not isinstance(trajectory, pd.DataFrame):
        raise TypeError("Trajectory must be a pandas DataFrame.")
    if trajectory.columns.duplicated().any():
        raise ValueError("Trajectory contains duplicate column names.")

    normalized = trajectory.copy()
    for alias, canonical in _COLUMN_ALIASES.items():
        if alias not in normalized.columns:
            continue
        if canonical in normalized.columns:
            if not normalized[alias].equals(normalized[canonical]):
                raise ValueError(
                    f"Conflicting values were provided for '{alias}' and "
                    f"'{canonical}'."
                )
            normalized = normalized.drop(columns=alias)
        else:
            normalized = normalized.rename(columns={alias: canonical})

    return normalized


def compute_piecewise_rul(
    df: pd.DataFrame,
    rul_cap: int = DEFAULT_RUL_CAP,
) -> pd.DataFrame:
    """Add per-engine RUL labels capped at ``rul_cap`` cycles."""

    normalized = _normalize_trajectory(df)
    required = {"engine_id", "cycle"}
    missing = sorted(required - set(normalized.columns))
    if missing:
        raise ValueError(f"Missing required C-MAPSS columns: {missing}")

    labeled = normalized.copy()
    final_cycles = labeled.groupby("engine_id")["cycle"].transform("max")
    labeled["RUL"] = (final_cycles - labeled["cycle"]).clip(
        lower=0,
        upper=rul_cap,
    )
    return labeled


def split_engines_no_leakage(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split trajectories by engine ID so no engine appears in both sets."""

    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Trajectory data must be a pandas DataFrame.")
    engine_column = "engine_id" if "engine_id" in df.columns else "unit_id"
    if engine_column not in df.columns:
        raise ValueError("Missing required C-MAPSS engine ID column.")

    engine_ids = df[engine_column].drop_duplicates().to_numpy()
    if len(engine_ids) < 2:
        raise ValueError("At least two engines are required for a split.")

    shuffled = np.random.default_rng(random_state).permutation(engine_ids)
    validation_count = max(1, int(round(len(shuffled) * val_fraction)))
    validation_ids = set(shuffled[:validation_count].tolist())
    validation_mask = df[engine_column].isin(validation_ids)
    train = df.loc[~validation_mask].copy()
    validation = df.loc[validation_mask].copy()
    return train, validation


def load_rul_model(models_dir: Path = MODELS_DIR) -> Any:
    """Load and validate the saved 24-feature RUL model artifact."""

    model_path = Path(models_dir) / MODEL_FILENAME
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained RUL model not found: {model_path}. "
            "Expected the existing best_rul_model.joblib artifact."
        )

    model = joblib.load(model_path)
    feature_count = getattr(model, "n_features_in_", None)
    if feature_count is None:
        feature_names = getattr(model, "feature_names_in_", None)
        feature_count = len(feature_names) if feature_names is not None else None
    if feature_count is None:
        raise ValueError(
            "Loaded RUL model does not expose its expected feature count."
        )
    try:
        feature_count = int(feature_count)
    except (TypeError, ValueError) as exc:
        raise ValueError("Loaded RUL model has an invalid feature count.") from exc
    if feature_count != len(FEATURE_COLUMNS):
        raise ValueError(
            "Loaded RUL model expects "
            f"{feature_count} features; {len(FEATURE_COLUMNS)} are required."
        )
    return model


def _latest_features(trajectory: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Validate a one-engine trajectory and return its latest raw features."""

    if trajectory.empty:
        raise ValueError("Engine trajectory cannot be empty.")

    normalized = _normalize_trajectory(trajectory)
    required = {"engine_id", "cycle", *FEATURE_COLUMNS}
    missing = sorted(required - set(normalized.columns))
    if missing:
        raise ValueError(f"Missing required C-MAPSS columns: {missing}")
    if normalized["engine_id"].isna().any():
        raise ValueError("Engine ID cannot contain missing values.")
    if normalized["engine_id"].nunique(dropna=False) != 1:
        raise ValueError("Provide observations for exactly one engine.")

    cycle_values = pd.to_numeric(normalized["cycle"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(cycle_values).all():
        raise ValueError("Cycle values must be finite numbers.")

    all_features = normalized.loc[:, FEATURE_COLUMNS]
    if all_features.isna().any().any():
        raise ValueError("Input features contain missing values.")
    try:
        feature_values = all_features.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Input features must be numeric.") from exc
    if not np.isfinite(feature_values).all():
        raise ValueError("Input features must contain only finite values.")

    sorted_positions = np.argsort(cycle_values, kind="stable")
    latest_position = int(sorted_positions[-1])
    latest = normalized.iloc[latest_position]
    latest_features = pd.DataFrame(
        [feature_values[latest_position]],
        columns=FEATURE_COLUMNS,
    )
    return latest, latest_features


def _predict_features(
    features: pd.DataFrame,
    model: Any,
    rul_cap: int = DEFAULT_RUL_CAP,
) -> np.ndarray:
    """Predict and clip RUL values for an already validated feature frame."""

    predict = getattr(model, "predict", None)
    if not callable(predict):
        raise TypeError("RUL model must provide a callable predict method.")

    try:
        predictions = np.asarray(predict(features), dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("RUL model returned non-numeric predictions.") from exc
    if len(predictions) != len(features):
        raise ValueError("RUL model returned an unexpected number of predictions.")
    if not np.isfinite(predictions).all():
        raise ValueError("RUL model returned NaN or infinite predictions.")
    return np.clip(predictions, 0, rul_cap)


def predict_rul(
    trajectory: pd.DataFrame,
    model: Any,
    preprocessor: Any | None = None,
) -> float:
    """Predict clipped RUL for one engine using the latest raw observation.

    ``preprocessor`` remains accepted for compatibility with the unified
    prediction service, but is intentionally unused because the saved model
    was trained on the 24 raw features without scaling or rolling features.
    """

    del preprocessor
    _, features = _latest_features(trajectory)
    return float(_predict_features(features, model)[0])


def predict_rul_from_artifacts(
    trajectory: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> float:
    """Predict RUL using the existing ``best_rul_model.joblib`` artifact."""

    return predict_rul(trajectory, load_rul_model(models_dir))


def _python_scalar(value: Any) -> Any:
    """Convert NumPy scalar values to JSON-compatible Python scalars."""

    return value.item() if isinstance(value, np.generic) else value


def predict_rul_from_notebook_model(
    trajectory: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Return a notebook-style RUL prediction detail dictionary."""

    model = load_rul_model(models_dir)
    latest, features = _latest_features(trajectory)
    prediction = float(_predict_features(features, model)[0])
    return {
        "engine_id": _python_scalar(latest["engine_id"]),
        "cycle": _python_scalar(latest["cycle"]),
        "predicted_rul": prediction,
        "unit": "cycles",
        "model": "Extra Trees",
    }


def evaluate_rul_predictions(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Calculate JSON-compatible MAE, RMSE, and R² values."""

    true_values = np.asarray(y_true, dtype=float).reshape(-1)
    predicted_values = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(true_values) != len(predicted_values) or len(true_values) < 2:
        raise ValueError("RUL metrics require at least two paired observations.")
    if not np.isfinite(true_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("RUL metrics require only finite values.")

    return {
        "MAE": float(mean_absolute_error(true_values, predicted_values)),
        "RMSE": float(np.sqrt(mean_squared_error(true_values, predicted_values))),
        "R2": float(r2_score(true_values, predicted_values)),
    }


def train_and_evaluate_rul(
    data_dir: Path = CMAPSS_DIR,
    subset: str = "FD001",
    rul_cap: int = DEFAULT_RUL_CAP,
    window: int = 5,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any] | None:
    """Evaluate the saved RUL model without training or replacing it.

    ``window`` remains in the signature for compatibility with older callers;
    inference intentionally uses no rolling-window features.
    """

    del window
    if not cmapss_files_available(data_dir, subset):
        print(f"C-MAPSS {subset} files are missing: {Path(data_dir)}")
        return None

    model = load_rul_model(models_dir)
    _, test_df, y_test = load_cmapss_subset(data_dir, subset)
    test_last_rows = (
        test_df.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", sort=True)
        .tail(1)
        .sort_values("engine_id")
    )

    if len(test_last_rows) != len(y_test):
        raise ValueError(
            "Number of test engines does not match the number of RUL labels."
        )

    y_test_values = pd.to_numeric(y_test, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y_test_values).all():
        raise ValueError("Test RUL labels must contain only finite numbers.")
    predictions = _predict_features(
        test_last_rows.loc[:, FEATURE_COLUMNS],
        model,
        rul_cap=rul_cap,
    )
    metrics = evaluate_rul_predictions(y_test_values, predictions)
    summary: dict[str, Any] = {
        "dataset": f"NASA C-MAPSS {subset}",
        "model": "Extra Trees",
        "model_file": MODEL_FILENAME,
        "test_engines": int(len(test_last_rows)),
        "test_metrics": metrics,
    }

    output_path = Path(models_dir) / "rul_module_test_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, allow_nan=False)
    return summary


def plot_rul_results(
    train_labeled: pd.DataFrame,
    y_test: Sequence[float] | np.ndarray,
    test_predictions: Mapping[str, Sequence[float] | np.ndarray],
    selected_model: str,
    kept_sensors: list[str] | None = None,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Save an actual-versus-predicted RUL scatter plot."""

    del train_labeled, kept_sensors
    if selected_model not in test_predictions:
        raise ValueError(f"No predictions found for model '{selected_model}'.")
    try:
        actual = np.asarray(y_test, dtype=float).reshape(-1)
        predicted = np.asarray(
            test_predictions[selected_model], dtype=float
        ).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("RUL plot inputs must be numeric.") from exc
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted RUL arrays must be non-empty and equal in length."
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("RUL plot inputs must contain only finite values.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 7))
    try:
        axis.scatter(actual, predicted, alpha=0.7)
        limits = [
            min(float(actual.min()), float(predicted.min())),
            max(float(actual.max()), float(predicted.max())),
        ]
        axis.plot(limits, limits, "r--", label="Perfect prediction")
        axis.set_xlabel("Actual RUL (cycles)")
        axis.set_ylabel("Predicted RUL (cycles)")
        axis.set_title(f"Actual vs Predicted RUL - {selected_model}")
        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "16_rul_actual_vs_predicted.png", dpi=150)
    finally:
        plt.close(fig)


def main() -> None:
    """Display the existing FD001 model status without running training."""

    files_available = cmapss_files_available()
    model = load_rul_model()
    print("NASA C-MAPSS FD001 RUL module")
    print(f"Model: {type(model).__name__}")
    print(f"Features: {len(FEATURE_COLUMNS)} raw features")
    print(f"Artifact: {MODELS_DIR / MODEL_FILENAME}")
    if not files_available:
        print(f"C-MAPSS FD001 files are missing from {CMAPSS_DIR}")


if __name__ == "__main__":
    main()
