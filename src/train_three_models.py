# -*- coding: utf-8 -*-
"""Train three representative models for mobile-home insurance prediction."""

from pathlib import Path
import warnings

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

import xgboost as xgb


warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "移动房车险数量"


def load_dataset(train_path: Path, test_path: Path):
    train_df = pd.read_csv(train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(test_path, encoding="utf-8-sig")
    train_df = train_df.drop(columns=[c for c in train_df.columns if c.startswith("Unnamed")])
    test_df = test_df.drop(columns=[c for c in test_df.columns if c.startswith("Unnamed")])
    return train_df, test_df


def metrics_dict(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_dataset(
        PROCESSED_DIR / "course_train_preprocess.csv",
        PROCESSED_DIR / "course_test_preprocess.csv",
    )

    x = train_df.drop(columns=[TARGET])
    y = train_df[TARGET]
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    x_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
        ),
    }

    rows = []
    trained = {}
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(x_train_scaled, y_train)
            val_pred = model.predict(x_val_scaled)
            val_prob = model.predict_proba(x_val_scaled)[:, 1]
            test_pred = model.predict(x_test_scaled)
            test_prob = model.predict_proba(x_test_scaled)[:, 1]
        else:
            model.fit(x_train, y_train)
            val_pred = model.predict(x_val)
            val_prob = model.predict_proba(x_val)[:, 1]
            test_pred = model.predict(x_test)
            test_prob = model.predict_proba(x_test)[:, 1]

        trained[name] = model
        for split, values in {
            "Validation": metrics_dict(y_val, val_pred, val_prob),
            "Test": metrics_dict(y_test, test_pred, test_prob),
        }.items():
            rows.append({"Model": name, "Split": split, **values})

    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    results.to_csv(OUTPUT_DIR / "three_model_results.csv", index=False, encoding="utf-8-sig")

    param_grid = {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1, 0.2],
        "n_estimators": [50, 100, 200],
    }
    grid_search = GridSearchCV(
        xgb.XGBClassifier(random_state=42, eval_metric="logloss"),
        param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(x_train, y_train)
    print("Best XGBoost params:", grid_search.best_params_)
    print("Best CV F1:", round(grid_search.best_score_, 4))


if __name__ == "__main__":
    main()
