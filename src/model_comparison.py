# -*- coding: utf-8 -*-
"""Compare six machine-learning models on the insurance dataset."""

from pathlib import Path
import time
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "reports" / "figures"
TARGET = "移动房车险数量"


def load_data(
    train_path: Path = PROCESSED_DIR / "full_train_preprocess.csv",
    test_path: Path = PROCESSED_DIR / "full_test_preprocess.csv",
):
    train_df = pd.read_csv(train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(test_path, encoding="utf-8-sig")
    train_df = train_df.drop(columns=[c for c in train_df.columns if c.startswith("Unnamed")])
    test_df = test_df.drop(columns=[c for c in test_df.columns if c.startswith("Unnamed")])
    return (
        train_df.drop(columns=[TARGET]),
        train_df[TARGET],
        test_df.drop(columns=[TARGET]),
        test_df[TARGET],
    )


def evaluate_model(y_true, y_pred, y_prob=None):
    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }
    results["AUC"] = roc_auc_score(y_true, y_prob if y_prob is not None else y_pred)
    return results


def run_model_comparison(x_train, y_train, x_test, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=10000, random_state=42, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced", max_depth=10),
        "Random Forest": RandomForestClassifier(
            n_estimators=50,
            random_state=42,
            class_weight="balanced",
            max_depth=10,
        ),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=5),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    results = []
    trained_models = {}
    for name, model in models.items():
        print(f"Training: {name}")
        start_time = time.time()
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        y_prob = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else None
        metrics = evaluate_model(y_test, y_pred, y_prob)
        metrics["Model"] = name
        metrics["Train Time(s)"] = round(time.time() - start_time, 3)
        results.append(metrics)
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    return results_df[["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "Train Time(s)"]], trained_models


def plot_comparison(results_df, save_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")
    metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    for idx, metric in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        bars = ax.bar(range(len(results_df)), results_df[metric], color=colors[idx], alpha=0.85)
        ax.set_xticks(range(len(results_df)))
        ax.set_xticklabels(results_df["Model"], rotation=45, ha="right", fontsize=9)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} Comparison", fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.25)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax = axes[1, 2]
    bars = ax.bar(range(len(results_df)), results_df["Train Time(s)"], color="#e67e22", alpha=0.85)
    ax.set_xticks(range(len(results_df)))
    ax.set_xticklabels(results_df["Model"], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Train Time (s)")
    ax.set_title("Training Time Comparison", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.3f}s", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_curves(trained_models, x_test, y_test, save_path: Path):
    plt.figure(figsize=(10, 8))
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
    for idx, (name, model) in enumerate(trained_models.items()):
        if not hasattr(model, "predict_proba"):
            continue
        y_prob = model.predict_proba(x_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=2, label=f"{name} (AUC = {auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def hyperparameter_tuning(x_train, y_train, x_test, y_test):
    model = RandomForestClassifier(random_state=42, class_weight="balanced")
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "criterion": ["gini", "entropy"],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring="f1", n_jobs=1)
    grid_search.fit(x_train, y_train)
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(x_test)
    y_prob = best_model.predict_proba(x_test)[:, 1]
    metrics = evaluate_model(y_test, y_pred, y_prob)
    return grid_search, metrics


def plot_feature_importance(model, feature_names, save_path: Path):
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices], color="#3498db", alpha=0.85)
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Feature Importance")
    plt.title("Top 15 Feature Importance", fontweight="bold")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_test, y_test = load_data()

    print("Dataset info:")
    print(f"  Features: {x_train.shape[1]}")
    print(f"  Train samples: {x_train.shape[0]}")
    print(f"  Test samples: {x_test.shape[0]}")
    print(f"  Train target distribution: {y_train.value_counts().to_dict()}")
    print(f"  Test target distribution: {y_test.value_counts().to_dict()}")

    results_df, trained_models = run_model_comparison(x_train, y_train, x_test, y_test)
    print(results_df.to_string(index=False))
    results_df.to_csv(OUTPUT_DIR / "model_comparison_results.csv", index=False, encoding="utf-8-sig")

    plot_comparison(results_df, FIGURE_DIR / "model_comparison_week14.png")
    plot_roc_curves(trained_models, x_test, y_test, FIGURE_DIR / "roc_curves_week14.png")

    best_model_name = results_df.loc[results_df["F1"].idxmax(), "Model"]
    print("Best model by F1:", best_model_name)
    grid_search, tuned_metrics = hyperparameter_tuning(x_train, y_train, x_test, y_test)
    print("Best Random Forest params:", grid_search.best_params_)
    print("Tuned Random Forest metrics:", tuned_metrics)
    plot_feature_importance(grid_search.best_estimator_, x_train.columns.tolist(), FIGURE_DIR / "feature_importance_week14.png")


if __name__ == "__main__":
    main()
