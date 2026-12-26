"""Module A: Supervised machine failure prediction (classical ML models).

Workflow (zero test-set leakage):
1. Load strictly separated dev (80%) and held-out test (20%) splits.
2. Benchmark a naive DummyClassifier baseline plus Logistic Regression, Decision Tree,
   Random Forest, XGBoost, and Support Vector Machine using Stratified 5-Fold CV
   on X_dev. Preprocessing + FeatureEngineer live INSIDE every Pipeline so folds
   never leak statistics into each other.
3. Tune key hyperparameters on X_dev via Stratified CV optimizing PR-AUC
   (average_precision), which is well-suited for rare-failure detection.
4. Compute out-of-fold (OOF) predicted probabilities on X_dev to choose a practical
   classification threshold (F2-score maximizes recall-weighted balance while keeping
   false alarms visible).
5. Select the winning model using CV PR-AUC (NOT test metrics!), refit on X_dev,
   and evaluate ONCE on the untouched held-out test set X_test.
6. Compute 95% bootstrap confidence intervals for test PR-AUC and Recall.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_INPUT_FEATURES,
    TARGET_COLUMN,
)
from src.data_processing import (
    build_preprocessor,
    clean_ai4i_dataset,
    get_feature_names,
    load_ai4i_dataset,
    split_ai4i_data,
)

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def load_splits(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load dev (train+val) and held-out test CSVs produced by data_processing."""
    dev_df = pd.read_csv(processed_dir / "dev.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    return (
        dev_df[RAW_INPUT_FEATURES],
        dev_df[TARGET_COLUMN].astype(int),
        test_df[RAW_INPUT_FEATURES],
        test_df[TARGET_COLUMN].astype(int),
    )


def build_candidate_pipelines(y_dev: pd.Series) -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    """Build classical ML Pipelines paired with compact hyperparameter grids."""
    n_neg = int((y_dev == 0).sum())
    n_pos = int((y_dev == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    candidates: dict[str, tuple[Pipeline, dict[str, Any]]] = {
        "Logistic Regression": (
            Pipeline(
                [
                    ("prep", build_preprocessor(include_engineered=True, scale_numeric=True)),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {"clf__C": [0.1, 1.0, 5.0, 10.0]},
        ),
        "Decision Tree": (
            Pipeline(
                [
                    ("prep", build_preprocessor(include_engineered=True, scale_numeric=False)),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "clf__max_depth": [4, 6, 8, 12],
                "clf__min_samples_leaf": [5, 10, 20],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("prep", build_preprocessor(include_engineered=True, scale_numeric=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=250,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "clf__max_depth": [8, 12, None],
                "clf__min_samples_leaf": [1, 3, 6],
            },
        ),
        "SVM (RBF)": (
            Pipeline(
                [
                    ("prep", build_preprocessor(include_engineered=True, scale_numeric=True)),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            class_weight="balanced",
                            probability=True,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "clf__C": [1.0, 5.0, 10.0],
                "clf__gamma": ["scale", 0.1],
            },
        ),
    }

    if HAS_XGBOOST:
        candidates["XGBoost"] = (
            Pipeline(
                [
                    ("prep", build_preprocessor(include_engineered=True, scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=250,
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="aucpr",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                            tree_method="hist",
                        ),
                    ),
                ]
            ),
            {
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
        )
    else:
        print("Note: xgboost is not installed; skipping XGBoost model.")

    return candidates


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalance-aware classification metrics and confusion counts."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = (
        float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    )

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 2.0,
) -> tuple[float, pd.DataFrame]:
    """Select probability threshold maximizing F-beta score on validation/OOF data.

    beta=2.0 weights Recall 2x more heavily than Precision, matching predictive
    maintenance priorities (missing a real failure is costlier than a false alarm).
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    rows: list[dict[str, float]] = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        fb = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": round(float(thr), 3),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "f2": float(fb),
                "fp": int(fp),
                "fn": int(fn),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_row = curve_df.sort_values(["f2", "recall", "precision"], ascending=False).iloc[0]
    return float(best_row["threshold"]), curve_df


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstrap: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict[str, list[float]]:
    """Compute 95% stratified-free bootstrap confidence intervals on test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_aucs, recalls, f1s = [], [], []
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        yhat = (yp >= threshold).astype(int)
        pr_aucs.append(average_precision_score(yt, yp))
        recalls.append(recall_score(yt, yhat, zero_division=0))
        f1s.append(f1_score(yt, yhat, zero_division=0))

    def _pct(arr: list[float]) -> list[float]:
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {
        "pr_auc_95ci": _pct(pr_aucs),
        "recall_95ci": _pct(recalls),
        "f1_95ci": _pct(f1s),
    }


def _slugify(name: str) -> str:
    return (
        name.lower()
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "_")
        .replace("-", "_")
    )


def plot_classification_results(
    cv_summary: dict[str, Any],
    test_metrics: dict[str, Any],
    best_name: str,
    y_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    threshold_df: pd.DataFrame,
    best_threshold: float,
    best_pipeline: Pipeline,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Save publication-quality evaluation plots for Module A."""
    sns.set_theme(style="whitegrid", palette="colorblind")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CV model comparison bar chart (excluding Dummy from scale distortion notice)
    rows = []
    for name, metrics in cv_summary.items():
        if name == "Dummy (Majority)":
            continue
        rows.append(
            {
                "Model": name,
                "PR-AUC (CV)": metrics["cv_pr_auc_mean"],
                "ROC-AUC (CV)": metrics["cv_roc_auc_mean"],
                "Recall (CV)": metrics["cv_recall_mean"],
                "F1 (CV)": metrics["cv_f1_mean"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("PR-AUC (CV)", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    comp_df.set_index("Model")[["PR-AUC (CV)", "ROC-AUC (CV)", "Recall (CV)", "F1 (CV)"]].plot(
        kind="barh", ax=ax, width=0.78
    )
    ax.set_title("5-Fold Stratified CV Comparison (Selection on Dev Set Only)")
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "07_model_cv_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. ROC and Precision-Recall curves on held-out test set
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name, probs in test_probs.items():
        if name == "Dummy (Majority)":
            continue
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC={roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{name} (AP={pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6, label="Random")
    axes[0].set_title("ROC Curves (Held-Out Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=8, loc="lower right")

    baseline_rate = float(np.mean(y_test))
    axes[1].axhline(baseline_rate, color="k", linestyle="--", linewidth=1, alpha=0.6, label=f"Baseline ({baseline_rate:.3f})")
    axes[1].set_title("Precision-Recall Curves (Held-Out Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "08_roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion Matrix for selected best model (at tuned threshold)
    cm_dict = test_metrics[best_name]["confusion_matrix"]
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Normal", "Pred: Failure"],
        yticklabels=["Actual: Normal", "Actual: Failure"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Test Confusion Matrix — {best_name}\n"
        f"(OOF-tuned threshold = {best_threshold:.2f})"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "09_best_model_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Threshold tuning curve (from OOF predictions on dev set)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision", linewidth=2)
    ax.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall", linewidth=2)
    ax.plot(threshold_df["threshold"], threshold_df["f1"], label="F1-Score", linewidth=1.8, linestyle="--")
    ax.plot(threshold_df["threshold"], threshold_df["f2"], label="F2-Score (recall-weighted)", linewidth=2.2)
    ax.axvline(best_threshold, color="#e76f51", linestyle=":", linewidth=2, label=f"Selected = {best_threshold:.2f}")
    ax.set_title(f"Threshold Trade-off on Out-of-Fold Dev Predictions ({best_name})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Metric Score")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "10_threshold_tuning.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Feature importance (for tree/linear winning model)
    clf = best_pipeline.named_steps["clf"]
    prep = best_pipeline.named_steps["prep"]
    feat_names = get_feature_names(prep)
    importances = None
    label = "Importance"
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        label = "Feature Importance"
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
        label = "|Coefficient|"

    if importances is not None and len(importances) == len(feat_names):
        imp_df = (
            pd.DataFrame({"Feature": feat_names, "Value": importances})
            .sort_values("Value", ascending=True)
        )
        fig, ax = plt.subplots(figsize=(8.8, 5.0))
        ax.barh(imp_df["Feature"], imp_df["Value"], color="#457b9d", edgecolor="black", linewidth=0.5)
        ax.set_title(f"{label} — {best_name}")
        ax.set_xlabel(label)
        fig.tight_layout()
        fig.savefig(out_dir / "11_feature_importance.png", bbox_inches="tight")
        plt.close(fig)


def train_and_evaluate_classical_models(
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run complete Module A training, CV selection, threshold tuning, and test eval."""
    models_dir.mkdir(parents=True, exist_ok=True)
    X_dev, y_dev, X_test, y_test = load_splits()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Naive baseline (majority class)
    dummy = Pipeline(
        [
            ("prep", build_preprocessor(include_engineered=True, scale_numeric=False)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]
    )
    dummy_scores = cross_validate(
        dummy,
        X_dev,
        y_dev,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"],
    )
    dummy.fit(X_dev, y_dev)

    cv_summary: dict[str, Any] = {
        "Dummy (Majority)": {
            "best_params": {},
            "cv_pr_auc_mean": round(float(dummy_scores["test_average_precision"].mean()), 4),
            "cv_pr_auc_std": round(float(dummy_scores["test_average_precision"].std()), 4),
            "cv_roc_auc_mean": round(float(dummy_scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(dummy_scores["test_roc_auc"].std()), 4),
            "cv_recall_mean": round(float(dummy_scores["test_recall"].mean()), 4),
            "cv_f1_mean": round(float(dummy_scores["test_f1"].mean()), 4),
            "cv_precision_mean": round(float(dummy_scores["test_precision"].mean()), 4),
            "cv_accuracy_mean": round(float(dummy_scores["test_accuracy"].mean()), 4),
            "fit_time_sec": 0.0,
        }
    }

    best_estimators: dict[str, Pipeline] = {"Dummy (Majority)": dummy}
    candidates = build_candidate_pipelines(y_dev)

    print(f"Training {len(candidates)} classical models with {CV_FOLDS}-fold Stratified CV on X_dev ({len(X_dev)} rows)...")
    for name, (pipeline, param_grid) in candidates.items():
        t0 = time.perf_counter()
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_dev, y_dev)
        elapsed = time.perf_counter() - t0

        best_est = search.best_estimator_
        best_estimators[name] = best_est

        # Compute full CV metric suite for the tuned estimator
        scores = cross_validate(
            best_est,
            X_dev,
            y_dev,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"],
            n_jobs=-1,
        )
        cv_summary[name] = {
            "best_params": search.best_params_,
            "cv_pr_auc_mean": round(float(scores["test_average_precision"].mean()), 4),
            "cv_pr_auc_std": round(float(scores["test_average_precision"].std()), 4),
            "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "cv_recall_mean": round(float(scores["test_recall"].mean()), 4),
            "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
            "cv_precision_mean": round(float(scores["test_precision"].mean()), 4),
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "fit_time_sec": round(float(elapsed), 2),
        }
        joblib.dump(best_est, models_dir / f"clf_{_slugify(name)}.joblib")
        print(
            f"  {name:22s} | CV PR-AUC={cv_summary[name]['cv_pr_auc_mean']:.4f} "
            f"± {cv_summary[name]['cv_pr_auc_std']:.4f} | "
            f"ROC-AUC={cv_summary[name]['cv_roc_auc_mean']:.4f} | "
            f"Recall={cv_summary[name]['cv_recall_mean']:.4f} | "
            f"{elapsed:.1f}s"
        )

    # 2. Select winner strictly by CV PR-AUC on dev set (never test set!)
    non_dummy = {k: v for k, v in cv_summary.items() if k != "Dummy (Majority)"}
    best_name = max(non_dummy, key=lambda k: non_dummy[k]["cv_pr_auc_mean"])
    best_pipeline = best_estimators[best_name]

    # 3. Tune classification threshold using OOF probabilities on dev set
    oof_probs = cross_val_predict(
        best_pipeline,
        X_dev,
        y_dev,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    best_threshold, threshold_df = find_optimal_threshold(y_dev.values, oof_probs, beta=2.0)
    threshold_df.to_csv(models_dir / "threshold_curve.csv", index=False)

    # 4. Final unbiased evaluation ONCE on untouched held-out X_test
    test_metrics: dict[str, Any] = {}
    test_probs: dict[str, np.ndarray] = {}
    for name, est in best_estimators.items():
        probs = est.predict_proba(X_test)[:, 1]
        test_probs[name] = probs
        thr = best_threshold if name == best_name else 0.5
        t_start = time.perf_counter()
        _ = est.predict_proba(X_test.iloc[:1])
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        metrics = compute_classification_metrics(y_test.values, probs, threshold=thr)
        metrics["single_inference_ms"] = round(float(latency_ms), 3)
        if name == best_name:
            metrics["default_050_metrics"] = compute_classification_metrics(
                y_test.values, probs, threshold=0.5
            )
            metrics["bootstrap_ci"] = bootstrap_ci(y_test.values, probs, best_threshold)
        test_metrics[name] = metrics

    # 5. Save best pipeline + structured reports
    best_bundle = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "threshold": best_threshold,
        "selection_criterion": "5-fold Stratified CV PR-AUC on dev set (80%)",
        "threshold_criterion": "OOF F2-score on dev set (recall-weighted)",
        "raw_input_features": RAW_INPUT_FEATURES,
        "cv_metrics": cv_summary[best_name],
        "test_metrics": test_metrics[best_name],
    }
    joblib.dump(best_bundle, models_dir / "best_failure_model.joblib")

    with open(models_dir / "model_comparison_cv.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)
    with open(models_dir / "final_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_model": best_name,
                "selected_threshold": best_threshold,
                "test_set_size": int(len(y_test)),
                "test_positive_count": int(y_test.sum()),
                "models": test_metrics,
            },
            f,
            indent=2,
        )

    plot_classification_results(
        cv_summary=cv_summary,
        test_metrics=test_metrics,
        best_name=best_name,
        y_test=y_test.values,
        test_probs=test_probs,
        threshold_df=threshold_df,
        best_threshold=best_threshold,
        best_pipeline=best_pipeline,
        out_dir=figures_dir,
    )

    best_t = test_metrics[best_name]
    print(f"\nSelected model (from CV on dev set): {best_name}")
    print(f"OOF-tuned threshold (F2-score): {best_threshold:.2f}")
    print(
        f"Held-out TEST metrics -> "
        f"PR-AUC={best_t['pr_auc']:.4f} (95% CI {best_t['bootstrap_ci']['pr_auc_95ci']}), "
        f"ROC-AUC={best_t['roc_auc']:.4f}, "
        f"Recall={best_t['recall']:.4f}, "
        f"Precision={best_t['precision']:.4f}, "
        f"F1={best_t['f1']:.4f}, "
        f"CM={best_t['confusion_matrix']}"
    )
    return {"cv_summary": cv_summary, "test_metrics": test_metrics, "best_name": best_name}


def train_and_evaluate_failure_modes(
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train independent mode classifiers without using mode flags as features."""
    df = clean_ai4i_dataset(load_ai4i_dataset())
    X = df[RAW_INPUT_FEATURES].copy()
    bundles: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {}

    for mode in LEAKAGE_COLUMNS:
        if mode not in df.columns:
            continue
        y = df[mode].astype(int)
        if y.nunique() < 2:
            continue
        splits = split_ai4i_data(X, y)
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor(include_engineered=True, scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        pipeline.fit(splits["X_train"], splits["y_train"])
        val_probs = pipeline.predict_proba(splits["X_val"])[:, 1]
        threshold, _ = find_optimal_threshold(splits["y_val"].to_numpy(), val_probs)
        test_probs = pipeline.predict_proba(splits["X_test"])[:, 1]
        metrics = compute_classification_metrics(
            splits["y_test"].to_numpy(), test_probs, threshold=threshold
        )
        bundles[mode] = {"pipeline": pipeline, "threshold": threshold}
        report[mode] = metrics

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundles, models_dir / "failure_mode_models.joblib")
    with (models_dir / "failure_mode_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


if __name__ == "__main__":
    train_and_evaluate_classical_models()
