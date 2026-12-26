"""Data loading, inspection, feature engineering, splitting, and preprocessing for AI4I 2020."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    AI4I_RAW_PATH,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_INPUT_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
    VAL_SIZE_OF_DEV,
)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add physics-informed features derived strictly from raw sensor readings.

    Derived features (no target information used -> zero leakage):
    - Temp diff [K]: Process temperature minus Air temperature (heat dissipation proxy).
    - Power [W]: Torque * angular velocity (Torque * rpm * 2*pi / 60).
    - Wear_Torque [min*Nm]: Tool wear * Torque (overstrain proxy).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_INPUT_FEATURES)
        df = X.copy()
        df["Temp diff [K]"] = (
            df["Process temperature [K]"] - df["Air temperature [K]"]
        )
        df["Power [W]"] = (
            df["Torque [Nm]"] * df["Rotational speed [rpm]"] * (2.0 * math.pi / 60.0)
        )
        df["Wear_Torque [min*Nm]"] = df["Tool wear [min]"] * df["Torque [Nm]"]
        return df


def load_ai4i_dataset(path: Path | str = AI4I_RAW_PATH) -> pd.DataFrame:
    """Load the raw AI4I 2020 CSV dataset and verify required columns exist."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"AI4I 2020 dataset not found at {path}. "
            "Place ai4i2020.csv inside data/raw/."
        )
    df = pd.read_csv(path)
    required = set(RAW_INPUT_FEATURES + [TARGET_COLUMN])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return a structured quality & EDA summary dict for AI4I 2020."""
    target_counts = df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    target_pct = (
        df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100
    ).round(3).to_dict()

    summary: dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "total_missing": int(df.isna().sum().sum()),
        "exact_duplicates": int(df.duplicated().sum()),
        "duplicate_product_ids": (
            int(df["Product ID"].duplicated().sum()) if "Product ID" in df.columns else 0
        ),
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "target_percentages": {str(k): float(v) for k, v in target_pct.items()},
        "type_counts": {
            str(k): int(v) for k, v in df["Type"].value_counts().to_dict().items()
        },
        "numeric_summary": df[NUMERIC_FEATURES].describe().round(3).to_dict(),
    }

    # Check failure mode indicators if present
    present_modes = [col for col in LEAKAGE_COLUMNS if col in df.columns]
    if present_modes:
        summary["failure_mode_counts"] = {
            col: int(df[col].sum()) for col in present_modes
        }
        any_mode = (df[present_modes].sum(axis=1) > 0).astype(int)
        summary["failure_vs_any_mode_mismatch"] = int(
            (df[TARGET_COLUMN] != any_mode).sum()
        )
        if "RNF" in present_modes:
            summary["rnf_with_failure"] = int(
                ((df["RNF"] == 1) & (df[TARGET_COLUMN] == 1)).sum()
            )
            summary["rnf_without_failure"] = int(
                ((df["RNF"] == 1) & (df[TARGET_COLUMN] == 0)).sum()
            )
        summary["failure_without_any_mode"] = int(
            ((df[TARGET_COLUMN] == 1) & (any_mode == 0)).sum()
        )
        summary["multi_mode_failures"] = int(
            (df[present_modes].sum(axis=1) > 1).sum()
        )

    # Outlier counts using IQR rule (diagnostic only; real extremes can indicate failures!)
    iqr_outliers: dict[str, dict[str, Any]] = {}
    for col in NUMERIC_FEATURES:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        outlier_df = df.loc[mask]
        iqr_outliers[col] = {
            "lower_bound": round(float(lower), 3),
            "upper_bound": round(float(upper), 3),
            "count": int(mask.sum()),
            "pct": round(float(mask.mean() * 100), 2),
            "failure_rate_in_outliers_pct": round(
                float(outlier_df[TARGET_COLUMN].mean() * 100) if len(outlier_df) else 0.0,
                2,
            ),
        }
    summary["iqr_outliers"] = iqr_outliers
    return summary


def clean_ai4i_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply basic non-destructive cleaning before feature/target separation.

    - Drops exact duplicate rows (if any).
    - Drops rows missing the target label (if any).
    - Does NOT drop sensor outliers because extreme readings often represent real failures.
    - Does NOT impute feature values here (imputation lives inside the fitted Pipeline
      after splitting to prevent data leakage).
    """
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    return cleaned


def get_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract raw input features (excluding IDs and leakage columns) and target."""
    X = df[RAW_INPUT_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # Safety assertion: ensure zero ID or failure-mode leakage columns slipped in
    forbidden = set(ID_COLUMNS + LEAKAGE_COLUMNS + [TARGET_COLUMN])
    overlap = forbidden & set(X.columns)
    if overlap:
        raise RuntimeError(f"Data leakage detected! Forbidden columns in X: {overlap}")
    return X, y


def split_ai4i_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    val_size_of_dev: float = VAL_SIZE_OF_DEV,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Create strict stratified dev/test and train/val/test splits.

    - X_test / y_test (20%) is strictly held out for ONE final unbiased evaluation.
    - X_dev / y_dev (80%) is used for cross-validation model selection and final refit.
    - X_train (64%) and X_val (16%) partition X_dev for ANN early stopping & threshold tuning.
    """
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=val_size_of_dev,
        stratify=y_dev,
        random_state=random_state,
    )
    return {
        "X_dev": X_dev.reset_index(drop=True),
        "y_dev": y_dev.reset_index(drop=True),
        "X_train": X_train.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "X_val": X_val.reset_index(drop=True),
        "y_val": y_val.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
    }


def build_preprocessor(
    include_engineered: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a scikit-learn preprocessing Pipeline taking RAW_INPUT_FEATURES.

    Keeping FeatureEngineer inside the Pipeline guarantees identical feature logic
    during CV folds, final training, test evaluation, and live dashboard inference.
    """
    num_cols = NUMERIC_FEATURES + (ENGINEERED_FEATURES if include_engineered else [])

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps: list[tuple[str, Any]] = []
    if include_engineered:
        steps.append(("engineer", FeatureEngineer()))
    steps.append(("preprocess", transformer))
    return Pipeline(steps=steps)


def build_sensor_only_preprocessor(include_engineered: bool = True) -> Pipeline:
    """Build numeric-only scaled preprocessor for geometric anomaly detection."""
    num_cols = NUMERIC_FEATURES + (ENGINEERED_FEATURES if include_engineered else [])
    transformer = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    steps: list[tuple[str, Any]] = []
    if include_engineered:
        steps.append(("engineer", FeatureEngineer()))
    steps.append(("preprocess", transformer))
    return Pipeline(steps=steps)


def get_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract output column names from a fitted build_preprocessor Pipeline."""
    ct: ColumnTransformer = preprocessor.named_steps["preprocess"]
    return list(ct.get_feature_names_out())


def save_processed_splits(
    splits: dict[str, Any], out_dir: Path = PROCESSED_DATA_DIR
) -> None:
    """Persist train, validation, dev, and held-out test splits as CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("dev", "train", "val", "test"):
        df_split = splits[f"X_{split_name}"].copy()
        df_split[TARGET_COLUMN] = splits[f"y_{split_name}"].values
        df_split.to_csv(out_dir / f"{split_name}.csv", index=False)


def run_preprocessing_pipeline() -> dict[str, Any]:
    """Load raw data, save EDA summary, split strictly, save splits & fitted preprocessor."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_ai4i_dataset()
    summary = inspect_dataset(raw_df)
    with open(MODELS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    cleaned_df = clean_ai4i_dataset(raw_df)
    X, y = get_features_and_target(cleaned_df)
    splits = split_ai4i_data(X, y)
    save_processed_splits(splits)

    # Fit standalone reference preprocessor on X_dev ONLY and save it
    preprocessor = build_preprocessor(include_engineered=True, scale_numeric=True)
    preprocessor.fit(splits["X_dev"])
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")

    print(
        f"Saved processed splits to {PROCESSED_DATA_DIR} "
        f"(train={len(splits['X_train'])}, val={len(splits['X_val'])}, "
        f"test={len(splits['X_test'])})"
    )
    print(f"Saved reference preprocessor to {MODELS_DIR / 'preprocessor.joblib'}")
    print(f"Output features ({len(get_feature_names(preprocessor))}): {get_feature_names(preprocessor)}")
    return splits


if __name__ == "__main__":
    run_preprocessing_pipeline()
