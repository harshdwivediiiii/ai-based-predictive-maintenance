"""Module D: Artificial Neural Network (TensorFlow/Keras) for failure prediction.

Architecture:
- Input: scaled numerical + engineered features + one-hot Product Type
- Hidden 1: Dense(64, ReLU, L2=1e-4) -> BatchNormalization -> Dropout(0.30)
- Hidden 2: Dense(32, ReLU, L2=1e-4) -> BatchNormalization -> Dropout(0.20)
- Hidden 3: Dense(16, ReLU)
- Output: Dense(1, Sigmoid) -> probability of Machine failure
- Loss: Binary Cross-Entropy with class_weight computed strictly from y_train
- Optimizer: Adam(lr=1e-3) with EarlyStopping & ReduceLROnPlateau on val_pr_auc
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_INPUT_FEATURES,
    TARGET_COLUMN,
)
from src.data_processing import build_preprocessor
from src.failure_prediction import (
    bootstrap_ci,
    compute_classification_metrics,
    find_optimal_threshold,
)


def build_ann_model(input_dim: int, learning_rate: float = 1e-3) -> keras.Model:
    """Create the regularized feedforward MLP for binary failure classification."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="sensor_features"),
            layers.Dense(
                64,
                activation="relu",
                kernel_regularizer=regularizers.l2(1e-4),
                name="hidden_1",
            ),
            layers.BatchNormalization(name="bn_1"),
            layers.Dropout(0.30, name="dropout_1"),
            layers.Dense(
                32,
                activation="relu",
                kernel_regularizer=regularizers.l2(1e-4),
                name="hidden_2",
            ),
            layers.BatchNormalization(name="bn_2"),
            layers.Dropout(0.20, name="dropout_2"),
            layers.Dense(16, activation="relu", name="hidden_3"),
            layers.Dense(1, activation="sigmoid", name="failure_probability"),
        ],
        name="predictive_maintenance_ann",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(curve="ROC", name="roc_auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def plot_ann_training_curves(history: keras.callbacks.History, out_dir: Path = FIGURES_DIR) -> None:
    """Plot training vs validation loss, accuracy, and PR-AUC curves."""
    sns.set_theme(style="whitegrid")
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    specs = [
        ("loss", "val_loss", "Binary Cross-Entropy Loss", "Loss"),
        ("accuracy", "val_accuracy", "Accuracy (Imbalanced Context)", "Accuracy"),
        ("pr_auc", "val_pr_auc", "PR-AUC (Monitored for Early Stopping)", "PR-AUC"),
    ]
    for ax, (tr_key, val_key, title, ylabel) in zip(axes, specs):
        ax.plot(epochs, hist[tr_key], linewidth=2, color="#457b9d", label="Train")
        ax.plot(epochs, hist[val_key], linewidth=2, color="#e76f51", label="Validation")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8.5)

    fig.suptitle("ANN Training & Validation Learning Curves (AI4I 2020)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "14_ann_training_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_all_models_test_comparison(
    classical_metrics_path: Path,
    ann_metrics: dict[str, Any],
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Compare classical ML models and the ANN side by side on the held-out test set."""
    if not classical_metrics_path.exists():
        return
    with open(classical_metrics_path, encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for name, m in data["models"].items():
        if name == "Dummy (Majority)":
            continue
        rows.append(
            {
                "Model": name,
                "PR-AUC": m["pr_auc"],
                "ROC-AUC": m["roc_auc"],
                "Recall": m["recall"],
                "Precision": m["precision"],
                "F1": m["f1"],
            }
        )
    rows.append(
        {
            "Model": "ANN (Keras MLP)",
            "PR-AUC": ann_metrics["test_metrics"]["pr_auc"],
            "ROC-AUC": ann_metrics["test_metrics"]["roc_auc"],
            "Recall": ann_metrics["test_metrics"]["recall"],
            "Precision": ann_metrics["test_metrics"]["precision"],
            "F1": ann_metrics["test_metrics"]["f1"],
        }
    )
    comp_df = pd.DataFrame(rows).sort_values("PR-AUC", ascending=True)

    sns.set_theme(style="whitegrid", palette="colorblind")
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    comp_df.set_index("Model")[["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1"]].plot(
        kind="barh", ax=ax, width=0.80
    )
    ax.set_title("Held-Out Test Set Comparison: Classical ML vs ANN")
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1.06)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "15_all_models_test_comparison.png", bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate_ann(
    epochs: int = 80,
    batch_size: int = 64,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Train ANN on train split, tune/early-stop on val split, evaluate once on test."""
    keras.utils.set_random_seed(RANDOM_STATE)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    X_train_raw, y_train = train_df[RAW_INPUT_FEATURES], train_df[TARGET_COLUMN].astype(int).values
    X_val_raw, y_val = val_df[RAW_INPUT_FEATURES], val_df[TARGET_COLUMN].astype(int).values
    X_test_raw, y_test = test_df[RAW_INPUT_FEATURES], test_df[TARGET_COLUMN].astype(int).values

    # Fit preprocessor strictly on X_train
    prep = build_preprocessor(include_engineered=True, scale_numeric=True)
    X_train = prep.fit_transform(X_train_raw).astype(np.float32)
    X_val = prep.transform(X_val_raw).astype(np.float32)
    X_test = prep.transform(X_test_raw).astype(np.float32)

    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    model = build_ann_model(input_dim=X_train.shape[1], learning_rate=1e-3)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=12,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc",
            mode="max",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=0,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.perf_counter() - t0

    # Threshold tuned ONLY on validation split (never test!)
    val_probs = model.predict(X_val, verbose=0).ravel()
    best_threshold, _ = find_optimal_threshold(y_val, val_probs, beta=2.0)
    val_metrics = compute_classification_metrics(y_val, val_probs, threshold=best_threshold)

    # Final unbiased evaluation ONCE on untouched held-out test set
    test_probs = model.predict(X_test, verbose=0).ravel()
    test_metrics = compute_classification_metrics(y_test, test_probs, threshold=best_threshold)
    test_metrics["default_050_metrics"] = compute_classification_metrics(
        y_test, test_probs, threshold=0.5
    )
    test_metrics["bootstrap_ci"] = bootstrap_ci(y_test, test_probs, best_threshold)

    # Save artifacts
    model.save(models_dir / "ann_model.keras")
    joblib.dump(prep, models_dir / "ann_preprocessor.joblib")

    ann_summary: dict[str, Any] = {
        "model_name": "ANN (Keras MLP)",
        "architecture": "Input -> Dense(64, ReLU, L2) -> BN -> Dropout(0.3) -> Dense(32, ReLU, L2) -> BN -> Dropout(0.2) -> Dense(16, ReLU) -> Dense(1, Sigmoid)",
        "input_dim": int(X_train.shape[1]),
        "epochs_trained": int(len(history.history["loss"])),
        "best_epoch_val_pr_auc": round(float(max(history.history["val_pr_auc"])), 4),
        "class_weight": {str(k): round(v, 3) for k, v in class_weight.items()},
        "training_time_sec": round(float(elapsed), 2),
        "threshold": best_threshold,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    with open(models_dir / "ann_metrics.json", "w", encoding="utf-8") as f:
        json.dump(ann_summary, f, indent=2)

    plot_ann_training_curves(history, out_dir=figures_dir)
    plot_all_models_test_comparison(models_dir / "final_test_metrics.json", ann_summary, out_dir=figures_dir)

    print(
        f"ANN trained for {ann_summary['epochs_trained']} epochs in {elapsed:.1f}s | "
        f"Val PR-AUC={val_metrics['pr_auc']:.4f} | Val-tuned threshold={best_threshold:.2f}"
    )
    print(
        f"ANN held-out TEST -> PR-AUC={test_metrics['pr_auc']:.4f} "
        f"(95% CI {test_metrics['bootstrap_ci']['pr_auc_95ci']}), "
        f"ROC-AUC={test_metrics['roc_auc']:.4f}, "
        f"Recall={test_metrics['recall']:.4f}, "
        f"Precision={test_metrics['precision']:.4f}, "
        f"F1={test_metrics['f1']:.4f}, "
        f"CM={test_metrics['confusion_matrix']}"
    )
    return ann_summary


if __name__ == "__main__":
    train_and_evaluate_ann()
