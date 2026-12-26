"""Command-line entry point for the predictive maintenance workflows."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from src.ann_model import train_and_evaluate_ann
from src.anomaly_detection import train_and_evaluate_anomaly_models
from src.data_processing import run_preprocessing_pipeline
from src.eda import generate_eda_figures
from src.failure_prediction import (
    train_and_evaluate_classical_models,
    train_and_evaluate_failure_modes,
)
from src.rul_prediction import train_and_evaluate_rul


def _run_all() -> None:
    run_preprocessing_pipeline()
    generate_eda_figures()
    train_and_evaluate_classical_models()
    train_and_evaluate_failure_modes()
    train_and_evaluate_anomaly_models()
    train_and_evaluate_ann()
    train_and_evaluate_rul()


def main() -> None:
    """Parse a workflow name and run only that requested workflow."""
    workflows: dict[str, Callable[[], object]] = {
        "preprocess": run_preprocessing_pipeline,
        "eda": generate_eda_figures,
        "failure": train_and_evaluate_classical_models,
        "failure_modes": train_and_evaluate_failure_modes,
        "anomaly": train_and_evaluate_anomaly_models,
        "ann": train_and_evaluate_ann,
        "rul": train_and_evaluate_rul,
        "all": _run_all,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=workflows, help="Workflow to run")
    args = parser.parse_args()
    workflows[args.workflow]()


if __name__ == "__main__":
    main()
