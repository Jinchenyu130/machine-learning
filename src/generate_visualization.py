# -*- coding: utf-8 -*-
"""Generate final report visualizations for three representative models."""

from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "reports" / "figures"
TARGET = "移动房车险数量"


def load_data():
    train_df = pd.read_csv(PROCESSED_DIR / "course_train_preprocess.csv", encoding="utf-8-sig")
    test_df = pd.read_csv(PROCESSED_DIR / "course_test_preprocess.csv", encoding="utf-8-sig")
    train_df = train_df.drop(columns=[c for c in train_df.columns if c.startswith("Unnamed")])
    test_df = test_df.drop(columns=[c for c in test_df.columns if c.startswith("Unnamed")])
    return train_df, test_df


def evaluate(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
    }


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_data()
    x_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    x_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    }

    results = {}
    predictions = {}
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(x_train_scaled, y_train)
            y_pred = model.predict(x_test_scaled)
            y_prob = model.predict_proba(x_test_scaled)[:, 1]
        else:
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            y_prob = model.predict_proba(x_test)[:, 1]
        results[name] = evaluate(y_test, y_pred, y_prob)
        predictions[name] = {"pred": y_pred, "prob": y_prob, "model": model}

    result_df = pd.DataFrame(results).T
    print(result_df)

    result_df[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", figsize=(10, 6))
    plt.title("三种模型性能指标对比")
    plt.xticks(rotation=0)
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "model_comparison.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, pred_data) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_test, pred_data["pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(f"{name} 混淆矩阵")
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    for name, pred_data in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, pred_data["prob"])
        auc = roc_auc_score(y_test, pred_data["prob"])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="随机基线")
    plt.title("ROC曲线对比")
    plt.xlabel("假正例率")
    plt.ylabel("真正例率")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=150)
    plt.close()

    rf_model = predictions["Random Forest"]["model"]
    importance = pd.Series(rf_model.feature_importances_, index=x_train.columns).sort_values(ascending=False).head(20)
    plt.figure(figsize=(10, 8))
    importance.sort_values().plot(kind="barh", color="#2C7FB8")
    plt.title("Random Forest 特征重要性 Top 20")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_importance.png", dpi=150)
    plt.close()

    target_counts = pd.DataFrame(
        {
            "训练集": y_train.value_counts().sort_index(),
            "测试集": y_test.value_counts().sort_index(),
        }
    )
    target_counts.plot(kind="bar", figsize=(8, 5), color=["#e76f51", "#2a9d8f"])
    plt.title("训练集与测试集目标变量分布")
    plt.xlabel("是否购买移动房车险")
    plt.ylabel("样本数")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "target_distribution.png", dpi=150)
    plt.close()

    top_features = importance.index[:15].tolist()
    plt.figure(figsize=(10, 8))
    sns.heatmap(train_df[top_features].corr(), cmap="coolwarm", center=0)
    plt.title("Top 15重要特征相关性热力图")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
