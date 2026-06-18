# -*- coding: utf-8 -*-
"""Train and evaluate the baseline Random Forest model."""

from pathlib import Path

import pandas as pd
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
TARGET = "移动房车险数量"


def load_data(path: Path):
    data = pd.read_csv(path, encoding="utf-8-sig")
    data = data.drop(columns=[c for c in data.columns if c.startswith("Unnamed")])
    x = data.drop(columns=[TARGET])
    y = data[TARGET]
    return x, y


def build_model(x, y):
    classifier = RandomForestClassifier(
        criterion="entropy",
        max_depth=10,
        n_estimators=100,
        random_state=42,
    )
    classifier.fit(x, y)
    return classifier


def test_model(classifier, test_x, test_y) -> None:
    pred_y = classifier.predict(test_x)
    print("Accuracy %.4f" % metrics.accuracy_score(test_y, pred_y))
    print("Precision %.4f" % metrics.precision_score(test_y, pred_y, zero_division=0))
    print("Recall %.4f" % metrics.recall_score(test_y, pred_y, zero_division=0))
    print("F1 %.4f" % metrics.f1_score(test_y, pred_y, zero_division=0))
    print("AUC %.4f" % metrics.roc_auc_score(test_y, pred_y))


if __name__ == "__main__":
    train_x, train_y = load_data(PROCESSED_DIR / "course_train_preprocess.csv")
    test_x, test_y = load_data(PROCESSED_DIR / "course_test_preprocess.csv")
    model = build_model(train_x, train_y)
    test_model(model, test_x, test_y)
