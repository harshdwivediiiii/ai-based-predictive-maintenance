"""Generate exploratory data analysis figures from the raw AI4I 2020 dataset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    ENGINEERED_FEATURES,
    FIGURES_DIR,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.data_processing import FeatureEngineer, load_ai4i_dataset


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", palette="colorblind")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def generate_eda_figures(out_dir: Path = FIGURES_DIR) -> list[Path]:
    """Create and save all EDA charts for AI4I 2020."""
    _setup_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_ai4i_dataset()
    df_eng = FeatureEngineer().fit_transform(df)
    saved: list[Path] = []

    # 1. Target class imbalance & failure-mode breakdown
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    bars = axes[0].bar(
        ["Normal (0)", "Failure (1)"],
        counts.values,
        color=["#2a9d8f", "#e76f51"],
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + len(df) * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_title("Machine Failure Class Imbalance")
    axes[0].set_ylabel("Number of Observations")
    axes[0].set_ylim(0, counts.max() * 1.18)

    mode_counts = df[LEAKAGE_COLUMNS].sum().sort_values(ascending=False)
    colors = ["#457b9d" if m != "RNF" else "#a8dadc" for m in mode_counts.index]
    bars2 = axes[1].bar(mode_counts.index, mode_counts.values, color=colors, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars2, mode_counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2,
            f"{int(val)}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_title("Failure Mode Flags (Excluded to Prevent Leakage)")
    axes[1].set_ylabel("Flag Count")
    axes[1].set_xlabel("Failure Mode Code (RNF often has Machine failure = 0)")
    fig.tight_layout()
    p1 = out_dir / "01_target_and_failure_modes.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Sensor distributions split by Machine failure
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    plot_cols = NUMERIC_FEATURES + ["Temp diff [K]"]
    for ax, col in zip(axes.ravel(), plot_cols):
        sns.kdeplot(
            data=df_eng[df_eng[TARGET_COLUMN] == 0],
            x=col,
            ax=ax,
            label="Normal (0)",
            color="#2a9d8f",
            fill=True,
            alpha=0.35,
            linewidth=1.8,
        )
        sns.kdeplot(
            data=df_eng[df_eng[TARGET_COLUMN] == 1],
            x=col,
            ax=ax,
            label="Failure (1)",
            color="#e76f51",
            fill=True,
            alpha=0.35,
            linewidth=1.8,
        )
        ax.set_title(f"{col}")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.suptitle("Sensor Feature Distributions: Normal vs Machine Failure", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    p2 = out_dir / "02_sensor_distributions.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Boxplots for outlier inspection
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.4))
    for ax, col in zip(axes, NUMERIC_FEATURES):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            palette={0: "#2a9d8f", 1: "#e76f51"},
            legend=False,
            ax=ax,
            fliersize=2.5,
        )
        ax.set_title(col.replace(" [", "\n["), fontsize=10)
        ax.set_xlabel("Failure (0=No, 1=Yes)")
        ax.set_ylabel("")
    fig.suptitle("Sensor Boxplots & Outliers by Machine Failure Status", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    p3 = out_dir / "03_sensor_boxplots_outliers.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Correlation heatmap (sensors + engineered features + target)
    corr_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES + [TARGET_COLUMN]
    corr = df_eng[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Correlation Matrix: Sensors, Engineered Features & Machine Failure")
    fig.tight_layout()
    p4 = out_dir / "04_correlation_heatmap.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Operating-region scatter plots highlighting physical failure boundaries
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    normal = df_eng[df_eng[TARGET_COLUMN] == 0]
    fail = df_eng[df_eng[TARGET_COLUMN] == 1]

    scatter_specs = [
        ("Rotational speed [rpm]", "Torque [Nm]", "Torque vs Rotational Speed (Power / Overstrain)"),
        ("Temp diff [K]", "Rotational speed [rpm]", "Speed vs Temp Diff (Heat Dissipation)"),
        ("Tool wear [min]", "Torque [Nm]", "Torque vs Tool Wear (Wear / Overstrain)"),
    ]
    for ax, (xcol, ycol, title) in zip(axes, scatter_specs):
        ax.scatter(
            normal[xcol],
            normal[ycol],
            c="#2a9d8f",
            s=8,
            alpha=0.22,
            label="Normal",
            rasterized=True,
        )
        ax.scatter(
            fail[xcol],
            fail[ycol],
            c="#e76f51",
            s=20,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.25,
            label="Failure",
        )
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.set_title(title, fontsize=10.5)
        ax.legend(fontsize=8.5, markerscale=1.3)
    fig.tight_layout()
    p5 = out_dir / "05_failure_mode_relationships.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6. Failure rate by Product Type
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    type_stats = (
        df.groupby("Type")[TARGET_COLUMN]
        .agg(["count", "sum", "mean"])
        .reindex(["L", "M", "H"])
    )
    type_stats["rate_pct"] = type_stats["mean"] * 100
    bars = ax.bar(
        type_stats.index,
        type_stats["rate_pct"],
        color=["#e76f51", "#e9c46a", "#2a9d8f"],
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, (_, row) in zip(bars, type_stats.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            row["rate_pct"] + 0.1,
            f"{row['rate_pct']:.2f}%\n({int(row['sum'])}/{int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Failure Rate by Product Quality Type")
    ax.set_xlabel("Product Type (L = Low, M = Medium, H = High)")
    ax.set_ylabel("Failure Rate (%)")
    ax.set_ylim(0, type_stats["rate_pct"].max() * 1.32)
    fig.tight_layout()
    p6 = out_dir / "06_failure_rate_by_type.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    # Save short metadata list
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "eda_figures.json", "w", encoding="utf-8") as f:
        json.dump([p.name for p in saved], f, indent=2)

    print(f"Generated {len(saved)} EDA figures in {out_dir}")
    return saved


if __name__ == "__main__":
    generate_eda_figures()
