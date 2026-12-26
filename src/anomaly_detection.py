"""Module B: Unsupervised anomaly detection for abnormal operating conditions.

Difference between Anomaly Detection and Supervised Failure Prediction:
- Supervised failure prediction learns decision boundaries directly from labeled
  failure examples (`Machine failure == 1`). It excels at recognizing *known*
  failure patterns.
- Unsupervised anomaly detection receives NO labels during training. It models
  what "normal/typical" sensor combinations look like and flags observations
  that deviate strongly — enabling discovery of *unusual or novel* operating
  conditions even without historical failure labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_INPUT_FEATURES,
    TARGET_COLUMN,
)
from src.data_processing import build_sensor_only_preprocessor


def build_anomaly_pipelines(contamination: float = 0.05) -> dict[str, Pipeline]:
    """Build unsupervised anomaly detection Pipelines (no target labels used)."""
    return {
        "Isolation Forest": Pipeline(
            [
                ("prep", build_sensor_only_preprocessor(include_engineered=True)),
                (
                    "detector",
                    IsolationForest(
                        n_estimators=250,
                        contamination=contamination,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Local Outlier Factor": Pipeline(
            [
                ("prep", build_sensor_only_preprocessor(include_engineered=True)),
                (
                    "detector",
                    LocalOutlierFactor(
                        n_neighbors=25,
                        contamination=contamination,
                        novelty=True,  # required to score unseen future observations
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "One-Class SVM": Pipeline(
            [
                ("prep", build_sensor_only_preprocessor(include_engineered=True)),
                (
                    "detector",
                    OneClassSVM(
                        kernel="rbf",
                        nu=contamination,
                        gamma="scale",
                    ),
                ),
            ]
        ),
    }


def _slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def score_anomalies(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return binary anomaly flags (1=anomaly, 0=normal) and raw normality scores.

    Higher raw score = more normal; lower (more negative) = more anomalous.
    """
    preds_raw = pipeline.predict(X)  # sklearn convention: -1 anomaly, +1 normal
    flags = (preds_raw == -1).astype(int)
    scores = pipeline.decision_function(X)
    return flags, scores


def plot_anomaly_results(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    results_flags: dict[str, np.ndarray],
    results_scores: dict[str, np.ndarray],
    pca_prep: Pipeline,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Create 2D PCA anomaly comparison and score distribution charts."""
    sns.set_theme(style="whitegrid")
    out_dir.mkdir(parents=True, exist_ok=True)

    X_scaled = pca_prep.transform(X_test)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    var_pct = pca.explained_variance_ratio_ * 100

    # 1. Side-by-side PCA scatter: 3 anomaly detectors + actual failures
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    panels = list(results_flags.items()) + [("Actual Machine Failure (Reference)", y_test)]

    for ax, (title, mask) in zip(axes.ravel(), panels):
        normal_idx = mask == 0
        anom_idx = mask == 1
        label_pos = "Anomaly" if "Actual" not in title else "Failure"
        color_pos = "#e63946" if "Actual" in title else "#f4a261"

        ax.scatter(
            coords[normal_idx, 0],
            coords[normal_idx, 1],
            c="#2a9d8f",
            s=10,
            alpha=0.30,
            label="Normal",
            rasterized=True,
        )
        ax.scatter(
            coords[anom_idx, 0],
            coords[anom_idx, 1],
            c=color_pos,
            s=28,
            alpha=0.90,
            edgecolors="black",
            linewidths=0.3,
            label=f"{label_pos} (n={int(anom_idx.sum())})",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}% var)")
        ax.set_ylabel(f"PC2 ({var_pct[1]:.1f}% var)")
        ax.legend(fontsize=8.5, markerscale=1.2)

    fig.suptitle(
        "Unsupervised Anomaly Detection vs Actual Failures (PCA Projection, Test Set)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "12_anomaly_pca_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Decision score distributions colored by actual failure status
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (name, scores) in zip(axes, results_scores.items()):
        sns.kdeplot(
            scores[y_test == 0],
            ax=ax,
            label="Normal (Actual=0)",
            color="#2a9d8f",
            fill=True,
            alpha=0.35,
        )
        sns.kdeplot(
            scores[y_test == 1],
            ax=ax,
            label="Failure (Actual=1)",
            color="#e76f51",
            fill=True,
            alpha=0.35,
        )
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Boundary (0)")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Normality Score (lower = more anomalous)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.suptitle("Anomaly Detector Score Separation on Held-Out Test Set", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "13_anomaly_score_distribution.png", bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate_anomaly_models(
    contamination: float = 0.05,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Fit unsupervised anomaly detectors on X_dev (NO labels!) and inspect on X_test."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dev_df = pd.read_csv(processed_dir / "dev.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    X_dev = dev_df[RAW_INPUT_FEATURES]
    X_test = test_df[RAW_INPUT_FEATURES]
    y_test = test_df[TARGET_COLUMN].astype(int).values

    pipelines = build_anomaly_pipelines(contamination=contamination)
    summary: dict[str, Any] = {
        "training_mode": "Fully unsupervised on X_dev (no Machine failure labels used)",
        "contamination_assumption": contamination,
        "test_set_size": int(len(X_test)),
        "test_failure_count": int(y_test.sum()),
        "models": {},
    }
    test_flags: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}

    print(f"Training {len(pipelines)} unsupervised anomaly detectors on X_dev ({len(X_dev)} rows, labels ignored)...")
    for name, pipe in pipelines.items():
        pipe.fit(X_dev)  # strictly NO y argument!
        flags, scores = score_anomalies(pipe, X_test)
        test_flags[name] = flags
        test_scores[name] = scores

        overlap = int(((flags == 1) & (y_test == 1)).sum())
        summary["models"][name] = {
            "test_flagged_count": int(flags.sum()),
            "test_flagged_pct": round(float(flags.mean() * 100), 2),
            "overlap_with_actual_failures": overlap,
            "diagnostic_failure_recall": round(float(recall_score(y_test, flags, zero_division=0)), 4),
            "diagnostic_precision": round(float(precision_score(y_test, flags, zero_division=0)), 4),
            "score_min": round(float(scores.min()), 4),
            "score_median": round(float(np.median(scores)), 4),
            "score_max": round(float(scores.max()), 4),
        }
        joblib.dump(pipe, models_dir / f"anomaly_{_slugify(name)}.joblib")
        print(
            f"  {name:22s} | Flagged={int(flags.sum()):3d} ({flags.mean()*100:.2f}%) | "
            f"Overlap w/ failures={overlap}/{int(y_test.sum())} "
            f"(Recall={summary['models'][name]['diagnostic_failure_recall']:.3f})"
        )

    # Fit PCA reference scaler on X_dev for clean visualization only
    pca_prep = build_sensor_only_preprocessor(include_engineered=True).fit(X_dev)
    plot_anomaly_results(X_test, y_test, test_flags, test_scores, pca_prep, out_dir=figures_dir)

    with open(models_dir / "anomaly_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    train_and_evaluate_anomaly_models()
