"""模型管道、交叉验证调参、阈值选择、评价与解释。"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, AnalysisConfig, ensure_output_dirs
from .exceptions import ModelingError
from .utils import write_json

COLORS = {"Logistic Regression": "#3B6FB6", "Random Forest": "#2A9D8F", "HistGradientBoosting": "#E08A3C", "Majority baseline": "#94A3B8"}
DISPLAY_NAMES = {
    "Majority baseline": "Majority baseline", "Logistic Regression": "Logistic Regression",
    "Random Forest": "Random Forest", "HistGradientBoosting": "HistGradientBoosting",
}
SHORT_NAMES = {"Logistic Regression": "Logistic", "Random Forest": "Random Forest", "HistGradientBoosting": "HGB", "Majority baseline": "Baseline"}


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """构建仅在训练折上拟合的预处理管道。"""
    if scale_numeric:
        numeric_steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    else:
        numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)


def build_model_specs(seed: int) -> dict[str, dict[str, Any]]:
    """三类学习器及调参网格；键名对应 Pipeline 的 model 步骤。"""
    logistic = Pipeline([
        ("preprocess", build_preprocessor(True)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=3000, solver="liblinear", random_state=seed)),
    ])
    forest = Pipeline([
        ("preprocess", build_preprocessor(False)),
        ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=1)),
    ])
    boosting = Pipeline([
        ("preprocess", build_preprocessor(False)),
        ("model", HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=seed)),
    ])
    return {
        "Logistic Regression": {
            "estimator": logistic, "tune": True,
            "param_grid": {"model__C": [0.01, 0.1, 1.0, 10.0]},
        },
        "Random Forest": {
            "estimator": forest, "tune": True,
            "param_grid": {
                "model__max_depth": [None, 16],
                "model__min_samples_leaf": [1, 5, 10],
                "model__max_features": ["sqrt", 0.3],
            },
        },
        "HistGradientBoosting": {
            "estimator": boosting, "tune": True,
            "param_grid": {
                "model__learning_rate": [0.05, 0.1],
                "model__max_iter": [200, 400],
                "model__max_leaf_nodes": [15, 31],
                "model__l2_regularization": [0.0, 1.0],
            },
        },
    }


def choose_threshold(y_true: pd.Series, probability: np.ndarray) -> tuple[float, float]:
    """在验证集上选择使正类 F1 最大的阈值；并列时取更接近 0.5 者。"""
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator, out=np.zeros_like(denominator), where=denominator > 0)
    if len(f1) == 0:
        return 0.5, 0.0
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12))
    index = int(best[np.argmin(np.abs(thresholds[best] - 0.5))])
    return float(thresholds[index]), float(f1[index])


def evaluate_binary(y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    """按指定阈值计算不平衡数据关心的一整套指标。"""
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "f1": float(f1_score(y_true, prediction, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, prediction, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _flatten_params(params: dict[str, Any]) -> dict[str, Any]:
    return {key.replace("model__", ""): value for key, value in params.items()}


def _save_tuning_cv(search: GridSearchCV, path: Path) -> pd.DataFrame:
    raw = search.cv_results_
    rows = []
    for i in range(len(raw["params"])):
        row: dict[str, Any] = _flatten_params(raw["params"][i])
        row.update({
            "mean_valid_pr_auc": float(raw["mean_test_score"][i]),
            "std_valid_pr_auc": float(raw["std_test_score"][i]),
            "rank": int(raw["rank_test_score"][i]),
        })
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["rank", "mean_valid_pr_auc"], ascending=[True, False])
    table.to_csv(path, index=False)
    return table


def _plot_curves(y_test: pd.Series, probabilities: dict[str, np.ndarray], path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titleweight": "bold", "axes.edgecolor": "#CBD5E1"})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    ax_roc, ax_pr = axes
    for name, probability in probabilities.items():
        label = SHORT_NAMES.get(name, name)
        color = COLORS.get(name, "#64748B")
        if name == "Majority baseline":
            auc = roc_auc_score(y_test, probability)
            ax_roc.plot([0, 1], [0, 1], color=color, linestyle=":", linewidth=1.0, label=f"Chance (AUC={auc:.2f})")
            ax_pr.axhline(average_precision_score(y_test, probability), color=color, linestyle=":", linewidth=1.0, label=f"Baseline (AP={average_precision_score(y_test, probability):.2f})")
            continue
        fpr, tpr, _ = roc_curve(y_test, probability)
        precision, recall, _ = precision_recall_curve(y_test, probability)
        ax_roc.plot(fpr, tpr, color=color, linewidth=1.7, label=f"{label} (AUC={roc_auc_score(y_test, probability):.3f})")
        ax_pr.plot(recall, precision, color=color, linewidth=1.7, label=f"{label} (AP={average_precision_score(y_test, probability):.3f})")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves on test set", xlim=(0, 1), ylim=(0, 1.02))
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves on test set", xlim=(0, 1), ylim=(0, 1.02))
    for ax in axes:
        ax.grid(alpha=0.4)
        ax.legend(loc="lower right" if ax is ax_roc else "lower left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_confusions(y_test: pd.Series, results: dict[str, Any], path: Path) -> None:
    names = ["Logistic Regression", "Random Forest", "HistGradientBoosting"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35))
    for ax, name in zip(axes, names):
        cm = results[name]["metrics"]["confusion_matrix"]
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        display = ConfusionMatrixDisplay(matrix, display_labels=["<=50K", ">50K"])
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format=",d")
        ax.set_title(SHORT_NAMES[name], fontsize=9.5)
        ax.set_xlabel("Predicted label", fontsize=8)
        ax.set_ylabel("True label" if name == "Logistic Regression" else "", fontsize=8)
        ax.tick_params(labelsize=7.5)
        for text in display.text_.ravel():
            text.set_fontsize(8.5)
    fig.suptitle("Confusion matrices at validation-selected thresholds", fontsize=10, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_coefficients(table: pd.DataFrame, path: Path) -> None:
    top = table.sort_values("coefficient", key=np.abs, ascending=False).head(14).sort_values("coefficient")
    colors = [COLORS["HistGradientBoosting"] if v > 0 else COLORS["Logistic Regression"] for v in top["coefficient"]]
    fig, ax = plt.subplots(figsize=(6.3, 3.35))
    ax.barh(top["display_name"], top["coefficient"], color=colors, height=0.68)
    ax.axvline(0, color="#64748B", linewidth=0.9)
    ax.set_xlabel("Log-odds coefficient (standardized numeric features)")
    ax.set_title("Logistic Regression: strongest positive and negative associations")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=7.6)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_importance(table: pd.DataFrame, model_name: str, path: Path) -> None:
    top = table.sort_values("importance_mean", ascending=False).head(10).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=COLORS[model_name], height=0.68, capsize=2)
    ax.set_xlabel("Drop in test PR-AUC after permutation")
    ax.set_title(f"Permutation importance of {SHORT_NAMES[model_name]} (test set, 8 repeats)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _readable_feature(name: str) -> str:
    if "__" in name:
        name = name.split("__")[-1]
    if "_" in name:
        prefix, rest = name.split("_", 1)
        if prefix in set(CATEGORICAL_FEATURES):
            return f"{prefix}={rest}"
    return name


def _subgroup_audit(frame: pd.DataFrame, model_name: str, path: Path) -> pd.DataFrame:
    rows = []
    for attribute in ("sex", "race"):
        for group, part in frame.groupby(attribute, observed=True):
            y = part["income_true"].to_numpy()
            pred = part["prediction"].to_numpy()
            actual_positive = int(y.sum())
            tp = int(((pred == 1) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())
            rows.append({
                "attribute": attribute, "group": str(group), "n": int(len(part)),
                "actual_positive_rate": float(y.mean()),
                "predicted_positive_rate": float(pred.mean()),
                "recall_tpr": float(tp / actual_positive) if actual_positive else None,
                "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
                "precision": float(tp / (tp + fp)) if (tp + fp) else None,
            })
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


def run_modeling(split: Any, bundle: Any, config: AnalysisConfig) -> dict[str, Any]:
    """训练全部模型、保存调参明细，并在独立测试集上做最终评价。"""
    if len(split.X_train) == 0 or len(split.y_val) == 0 or len(split.y_test) == 0:
        raise ModelingError("训练、验证或测试集为空，无法建模。")
    ensure_output_dirs(config)
    results_dir = Path(config.results_dir)
    figures_dir = Path(config.figures_dir)
    y_train = split.y_train.reset_index(drop=True)
    y_val = split.y_val.reset_index(drop=True)
    y_test = split.y_test.reset_index(drop=True)
    X_test = split.X_test.reset_index(drop=True)
    if int(y_train.sum()) == 0 or int(y_val.sum()) == 0 or int(y_test.sum()) == 0:
        raise ModelingError("某个数据划分中没有正类样本，请检查标签或划分。")

    results: dict[str, Any] = {"seed": config.seed, "cv_folds": config.cv_folds}
    test_probabilities: dict[str, np.ndarray] = {}
    tuning_rows: list[dict[str, Any]] = []
    predictions_frame = pd.DataFrame({
        "income_true": y_test.astype(int),
        **bundle.clean.loc[split.X_test.index, ["sex", "race", "age", "education", "occupation", "hours-per-week"]].reset_index(drop=True),
    })
    predictions_frame["income_true"] = y_test.astype(int).values

    baseline = DummyClassifier(strategy="prior").fit(split.X_train, split.y_train)
    baseline_val = baseline.predict_proba(split.X_val)[:, 1]
    baseline_test = baseline.predict_proba(split.X_test)[:, 1]
    # 多数类基线始终以 0.5 为阈值，即预测所有样本属于多数类（<=50K）。
    threshold, validation_f1 = 0.5, 0.0
    results["Majority baseline"] = {
        "best_params": {}, "cv_pr_auc_mean": None, "cv_pr_auc_std": None,
        "validation_f1_at_threshold": validation_f1, "tuning_seconds": 0.0,
        "metrics": evaluate_binary(y_test, baseline_test, threshold),
    }
    test_probabilities["Majority baseline"] = baseline_test

    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed)
    for name, spec in build_model_specs(config.seed).items():
        search = GridSearchCV(
            estimator=spec["estimator"], param_grid=spec["param_grid"], scoring="average_precision",
            cv=cv, n_jobs=config.n_jobs, refit=True, error_score="raise", return_train_score=False,
        )
        started = time.perf_counter()
        search.fit(split.X_train, y_train)
        tuning_seconds = time.perf_counter() - started
        best_index = int(search.best_index_)
        best_params = _flatten_params(search.best_params_)
        _save_tuning_cv(search, results_dir / f"tuning_{name.lower().replace(' ', '_')}.csv")
        best_model = search.best_estimator_
        val_probability = best_model.predict_proba(split.X_val)[:, 1]
        threshold, validation_f1 = choose_threshold(y_val, val_probability)
        started = time.perf_counter()
        test_probability = best_model.predict_proba(split.X_test)[:, 1]
        inference_seconds = time.perf_counter() - started
        if not np.all(np.isfinite(test_probability)) or test_probability.min() < -1e-12 or test_probability.max() > 1 + 1e-12:
            raise ModelingError(f"模型 {name} 输出了非法概率，无法评价。")
        test_probability = np.clip(test_probability, 0.0, 1.0)
        metrics = evaluate_binary(y_test, test_probability, threshold)
        cv_std = float(search.cv_results_["std_test_score"][best_index])
        results[name] = {
            "best_params": best_params,
            "cv_pr_auc_mean": float(search.best_score_),
            "cv_pr_auc_std": cv_std,
            "validation_f1_at_threshold": validation_f1,
            "tuning_seconds": float(tuning_seconds),
            "test_inference_seconds": float(inference_seconds),
            "metrics": metrics,
        }
        test_probabilities[name] = test_probability
        predictions_frame[f"proba_{name.lower().replace(' ', '_')}"] = test_probability
        predictions_frame[f"pred_{name.lower().replace(' ', '_')}"] = (test_probability >= threshold).astype(int)
        tuning_rows.append({
            "model": name, "n_candidates": int(len(search.cv_results_["params"])),
            "cv_folds": config.cv_folds, "best_cv_pr_auc": float(search.best_score_),
            "cv_std": cv_std, "best_params": str(best_params),
            "tuning_seconds_parallel": float(tuning_seconds), "test_inference_seconds": float(inference_seconds),
            "threshold": threshold,
        })

    candidates = ["Logistic Regression", "Random Forest", "HistGradientBoosting"]
    primary = max(candidates, key=lambda name: results[name]["cv_pr_auc_mean"])
    results["primary_model"] = primary
    results["test_positive_rate"] = float(y_test.mean())
    pd.DataFrame(tuning_rows).to_csv(results_dir / "tuning_summary.csv", index=False)

    comparison_rows = []
    for name in ["Majority baseline"] + candidates:
        row = {"model": name, **{k: v for k, v in results[name]["metrics"].items() if k != "confusion_matrix"}}
        row["cv_pr_auc_mean"] = results[name]["cv_pr_auc_mean"]
        row["cv_pr_auc_std"] = results[name]["cv_pr_auc_std"]
        comparison_rows.append(row)
    pd.DataFrame(comparison_rows).to_csv(results_dir / "model_comparison.csv", index=False)

    _plot_curves(y_test, test_probabilities, figures_dir / "model_roc_pr.png")
    _plot_confusions(y_test, results, figures_dir / "model_confusions.png")

    # 逻辑回归系数与优势比：数值特征经过标准化，分类特征以 drop='first' 的基准水平为参照。
    logistic = results["Logistic Regression"]
    # 重新获取最佳模型仅用于解释同一已拟合模型：从上面的训练循环未保留对象，因此在此按最佳参数重建拟合。
    logistic_spec = build_model_specs(config.seed)["Logistic Regression"]["estimator"]
    logistic_best = clone(logistic_spec).set_params(**{f"model__{k}": v for k, v in logistic["best_params"].items()})
    logistic_best.fit(split.X_train, y_train)
    names = logistic_best.named_steps["preprocess"].get_feature_names_out()
    coefficients = logistic_best.named_steps["model"].coef_[0]
    coeff_table = pd.DataFrame({"feature": names, "coefficient": coefficients})
    coeff_table["odds_ratio"] = np.exp(coeff_table["coefficient"])
    coeff_table["display_name"] = coeff_table["feature"].map(_readable_feature)
    coeff_table["abs_coefficient"] = coeff_table["coefficient"].abs()
    coeff_table = coeff_table.sort_values("abs_coefficient", ascending=False)
    coeff_table.to_csv(results_dir / "logistic_coefficients.csv", index=False)
    _plot_coefficients(coeff_table, figures_dir / "model_logistic_coefficients.png")

    # 在训练阶段已选择的最佳树模型上做测试集排列重要性；不依据测试集挑选模型。
    tree_names = ["Random Forest", "HistGradientBoosting"]
    best_tree = max(tree_names, key=lambda name: results[name]["cv_pr_auc_mean"])
    tree_spec = build_model_specs(config.seed)[best_tree]["estimator"]
    tree_best = clone(tree_spec).set_params(**{f"model__{k}": v for k, v in results[best_tree]["best_params"].items()})
    tree_best.fit(split.X_train, y_train)
    perm = permutation_importance(tree_best, split.X_test, y_test, scoring="average_precision", n_repeats=8, random_state=config.seed, n_jobs=config.n_jobs)
    importance = pd.DataFrame({
        "feature": list(split.X_test.columns), "importance_mean": perm.importances_mean, "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(results_dir / "permutation_importance.csv", index=False)
    _plot_importance(importance, best_tree, figures_dir / "model_permutation_importance.png")
    results["best_tree_for_interpretation"] = best_tree

    primary_frame = predictions_frame[[
        "income_true", f"proba_{primary.lower().replace(' ', '_')}", f"pred_{primary.lower().replace(' ', '_')}",
        "sex", "race", "age", "education", "occupation", "hours-per-week",
    ]].copy()
    primary_frame.columns = ["income_true", "probability", "prediction", "sex", "race", "age", "education", "occupation", "hours-per-week"]
    subgroup_table = _subgroup_audit(primary_frame, primary, results_dir / "subgroup_metrics.csv")
    predictions_frame.to_csv(results_dir / "test_predictions.csv", index=False)
    results["subgroup_audit_model"] = primary
    results["subgroup_metrics"] = subgroup_table.to_dict(orient="records")
    write_json(results_dir / "model_results.json", results)
    return results
