"""探索性分析与可复现图形输出。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import NUMERIC_COLUMNS, AnalysisConfig, ensure_output_dirs
from .utils import write_json

BLUE = "#3B6FB6"
ORANGE = "#E08A3C"
GRAY = "#7A8699"
INK = "#243247"


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": "#475569",
        "ytick.color": "#475569", "grid.color": "#E2E8F0", "grid.linewidth": 0.7,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _rate_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = frame.groupby(column, observed=True)["income_high"].agg(["size", "mean"]).reset_index()
    grouped = grouped.rename(columns={"size": "n", "mean": "high_income_rate"})
    grouped["high_income_count"] = (grouped["n"] * grouped["high_income_rate"]).round().astype(int)
    return grouped.sort_values(["high_income_rate", "n"], ascending=[False, False]).reset_index(drop=True)


def _plot_target(frame: pd.DataFrame, out: Path) -> None:
    counts = frame["income_high"].value_counts().sort_index()
    labels = ["<=50K", ">50K"]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    bars = ax.bar(labels, counts.values, color=[BLUE, ORANGE], width=0.52)
    total = counts.sum()
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + total * 0.012,
                f"{value:,}  ({value / total:.1%})", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(counts.values) * 1.16)
    ax.set_ylabel("Number of records")
    ax.set_title("Class distribution of annual income")
    ax.grid(axis="x", visible=False)
    _save(fig, out)


def _plot_education(edu: pd.DataFrame, overall: float, out: Path) -> None:
    ordered = edu.sort_values("high_income_rate", ascending=True)
    fig, ax = plt.subplots(figsize=(6.3, 4.55))
    colors = [ORANGE if v >= overall else BLUE for v in ordered["high_income_rate"]]
    bars = ax.barh(ordered["education"], ordered["high_income_rate"] * 100, color=colors, height=0.72)
    ax.axvline(overall * 100, color=GRAY, linestyle="--", linewidth=1.1)
    ax.text(overall * 100 + 1.0, len(ordered) - 0.3, f"Overall {overall:.1%}", color=GRAY, fontsize=8)
    for bar, (_, row) in zip(bars, ordered.iterrows()):
        ax.text(bar.get_width() + 1.1, bar.get_y() + bar.get_height() / 2,
                f"{row['high_income_rate'] * 100:.1f}%  (n={int(row['n']):,})", va="center", fontsize=7.4)
    ax.set_xlim(0, 92)
    ax.set_xlabel("Share of records with income >50K (%)")
    ax.set_title("High-income share rises sharply with education level")
    ax.grid(axis="y", visible=False)
    _save(fig, out)


def _plot_age_hours(frame: pd.DataFrame, age_bins: list[Any], hour_bins: list[Any], out: Path) -> None:
    age_labels = [str(interval) for interval in age_bins]
    hour_labels = [str(interval) for interval in hour_bins]
    work = frame.copy()
    work["age_group"] = pd.cut(work["age"], bins=[16, 24, 34, 44, 54, 64, 120], labels=age_labels)
    work["hours_group"] = pd.cut(work["hours-per-week"], bins=[0, 20, 34, 39, 40, 44, 59, 168], labels=hour_labels)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75))
    for ax, col, labels, title, color in [
        (axes[0], "age_group", age_labels, "By age group", BLUE),
        (axes[1], "hours_group", hour_labels, "By weekly working hours", ORANGE),
    ]:
        rates = work.groupby(col, observed=True)["income_high"].agg(["mean", "size"])
        x = np.arange(len(rates))
        ax.bar(x, rates["mean"] * 100, color=color, width=0.68)
        ax.set_xticks(x, [str(v) for v in rates.index], rotation=30, ha="right", fontsize=7.4)
        ax.set_ylabel("Share >50K (%)")
        ax.set_title(title)
        ax.set_ylim(0, max(rates["mean"].max() * 118, 8))
        for i, value in enumerate(rates["mean"] * 100):
            ax.text(i, value + 1.0, f"{value:.0f}%", ha="center", fontsize=7.1)
        ax.grid(axis="x", visible=False)
    fig.supxlabel("Age group (left) and hours per week category (right)", fontsize=8, y=-0.07)
    fig.tight_layout()
    _save(fig, out)


def run_eda(bundle: Any, config: AnalysisConfig) -> dict[str, Any]:
    """生成分组统计、摘要 JSON 与三张报告图。"""
    ensure_output_dirs(config)
    _style()
    frame = bundle.clean
    results_dir = Path(config.results_dir)
    figures_dir = Path(config.figures_dir)
    overall = float(frame["income_high"].mean())

    edu = _rate_table(frame, "education")
    edu["education_num"] = frame.groupby("education")["education-num"].median().reindex(edu["education"]).values
    tables = {
        "education": edu,
        "sex": _rate_table(frame, "sex"),
        "race": _rate_table(frame, "race"),
        "marital_status": _rate_table(frame, "marital-status"),
        "occupation": _rate_table(frame, "occupation"),
    }
    for name, table in tables.items():
        table.to_csv(results_dir / f"eda_{name}.csv", index=False)

    numeric_cols = NUMERIC_COLUMNS + ["income_high"]
    correlations = frame[numeric_cols].corr(method="spearman")
    correlations.to_csv(results_dir / "eda_numeric_spearman.csv")
    target_corr = correlations["income_high"].drop("income_high").sort_values(key=np.abs, ascending=False)

    counts = frame["income_high"].value_counts().sort_index()
    income_dist = {str(k): {"count": int(v), "share": float(v / len(frame))} for k, v in counts.items()}
    _plot_target(frame, figures_dir / "eda_target.png")
    _plot_education(edu, overall, figures_dir / "eda_education.png")
    age_labels = ["17-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    hour_labels = ["1-20", "21-34", "35-39", "40", "41-44", "45-59", "60+"]
    _plot_age_hours(frame, age_labels, hour_labels, figures_dir / "eda_age_hours.png")

    summary: dict[str, Any] = {
        "overall_high_income_rate": overall,
        "income_distribution": income_dist,
        "top_education_high_income": edu.head(4).to_dict(orient="records"),
        "bottom_education_high_income": edu.tail(3).to_dict(orient="records"),
        "sex": tables["sex"].to_dict(orient="records"),
        "race": tables["race"].to_dict(orient="records"),
        "top_occupations": tables["occupation"].head(6).to_dict(orient="records"),
        "marital": tables["marital_status"].head(4).to_dict(orient="records"),
        "spearman_with_income": target_corr.to_dict(),
        "education_rate_range": [float(edu["high_income_rate"].min()), float(edu["high_income_rate"].max())],
    }
    write_json(results_dir / "eda_summary.json", summary)
    return summary
