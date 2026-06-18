# -*- coding: utf-8 -*-
"""Preprocess the insurance dataset.

Reads raw Excel files from data/raw and writes processed CSV files to
data/processed. The target column is "移动房车险数量".
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "reports" / "figures"
TARGET = "移动房车险数量"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_excel(RAW_DIR / "data.xlsx")
    test = pd.read_excel(RAW_DIR / "eval.xlsx")

    print("Raw train/test shape:", train.shape, test.shape)
    print("Train describe:")
    print(train.describe())
    print("Test describe:")
    print(test.describe())

    train["source"] = "train"
    test["source"] = "test"
    data = pd.concat([train, test], ignore_index=True, sort=False)

    nan_count = data.isnull().sum().sort_values(ascending=False)
    nan_ratio = nan_count / len(data)
    nan_data = pd.concat([nan_count, nan_ratio], axis=1, keys=["count", "ratio"])
    print("Top missing columns:")
    print(nan_data.head(10))

    unique_count = data.apply(lambda x: len(x.unique())).sort_values(ascending=False)
    print("Top unique-count columns:")
    print(unique_count.head(10))

    train = data.loc[data["source"] == "train"].drop(columns=["source"])
    test = data.loc[data["source"] == "test"].drop(columns=["source"])

    plot_data = train[["购买力水平", TARGET]]
    ax = plot_data.boxplot(column="购买力水平", by=TARGET)
    ax.set_xlabel(TARGET)
    ax.set_ylabel("购买力水平")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "purchasing_power_boxplot.png", dpi=150)
    plt.close()

    corr_target = train.corr(numeric_only=True)[TARGET]
    important_features = corr_target[np.abs(corr_target) >= 0.01].index.tolist()
    print("Selected feature count:", len(important_features))

    train = train[important_features]
    test = test[important_features]

    skewness = train.iloc[:, :-1].apply(lambda x: x.skew()).sort_values(ascending=False)
    skewness = skewness[abs(skewness) > 0.5]
    train.loc[:, skewness.index] = np.log1p(train[skewness.index])

    skewness = test.iloc[:, :-1].apply(lambda x: x.skew()).sort_values(ascending=False)
    skewness = skewness[abs(skewness) > 0.5]
    test.loc[:, skewness.index] = np.log1p(test[skewness.index])

    train.to_csv(PROCESSED_DIR / "full_train_preprocess.csv", encoding="utf-8-sig")
    test.to_csv(PROCESSED_DIR / "full_test_preprocess.csv", encoding="utf-8-sig")

    print("Saved:")
    print(PROCESSED_DIR / "full_train_preprocess.csv")
    print(PROCESSED_DIR / "full_test_preprocess.csv")
    print("Target distribution:")
    print(train[TARGET].value_counts())


if __name__ == "__main__":
    main()
