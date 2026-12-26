"""Shared paths, constants, and schema definitions."""

from pathlib import Path

# Reproducibility seed used across splits, classical models, anomaly models, and ANN
RANDOM_STATE = 42

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dataset paths
AI4I_RAW_PATH = RAW_DATA_DIR / "ai4i2020.csv"
CMAPSS_DIR = RAW_DATA_DIR / "cmapss"
PREDICTION_HISTORY_PATH = PROCESSED_DATA_DIR / "prediction_history.csv"

# AI4I 2020 schema definitions
ID_COLUMNS = ["UDI", "Product ID"]
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_FEATURES = [
    "Temp diff [K]",
    "Power [W]",
    "Wear_Torque [min*Nm]",
]
RAW_INPUT_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Machine failure"
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
VALID_PRODUCT_TYPES = ("L", "M", "H")

# Sensible physical bounds for input validation (generous margin beyond training extremes)
SENSOR_VALID_BOUNDS = {
    "Air temperature [K]": (250.0, 350.0),
    "Process temperature [K]": (250.0, 400.0),
    "Rotational speed [rpm]": (0.0, 5000.0),
    "Torque [Nm]": (0.0, 200.0),
    "Tool wear [min]": (0.0, 500.0),
}

# Dataset split ratios
TEST_SIZE = 0.20          # 20% untouched held-out test set
VAL_SIZE_OF_DEV = 0.20    # 20% of remaining 80% -> 16% overall validation set
CV_FOLDS = 5
