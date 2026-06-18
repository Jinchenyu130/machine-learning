# Mobile Home Insurance Purchase Prediction

This repository contains a machine-learning course project for predicting whether an insurance customer will purchase mobile home insurance (`移动房车险数量`). The project covers data preprocessing, feature selection, model training, model comparison, hyperparameter tuning, visualization, and report writing.

## Project Structure

```text
.
├── data/
│   ├── raw/                 # Original Excel datasets
│   └── processed/           # Preprocessed CSV datasets
├── docs/                    # Weekly notes and experiment writeups
├── reports/
│   ├── figures/             # Final report figures
│   └── machine_learning_experiment_report.docx
├── src/                     # Python source code
├── requirements.txt
└── README.md
```

## Data

The target variable is `移动房车险数量`, treated as a binary classification label.

Two processed data versions are kept:

- `data/processed/course_train_preprocess.csv` and `course_test_preprocess.csv`: final report dataset used by the three-model visualization.
- `data/processed/full_train_preprocess.csv` and `full_test_preprocess.csv`: full processed dataset used by the six-model comparison.

## Models

The project compares several machine-learning models:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Naive Bayes
- KNN
- XGBoost

The final report uses multiple metrics because the dataset is class-imbalanced. Accuracy alone can be misleading, so the project also evaluates Precision, Recall, F1-score, and AUC.

## Key Findings

- Random Forest achieved the best F1-score in the six-model comparison.
- Logistic Regression and Naive Bayes had higher recall but lower precision.
- Gradient Boosting had competitive AUC, but its recall was unstable on the imbalanced dataset.
- Important features included existing insurance status/count, purchasing power, income, and customer category.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run preprocessing from raw Excel files:

```bash
python src/preprocess.py
```

Train and evaluate the baseline Random Forest model:

```bash
python src/baseline_model.py
```

Train the three representative models used in the final report:

```bash
python src/train_three_models.py
```

Run the six-model comparison and Random Forest hyperparameter tuning:

```bash
python src/model_comparison.py
```

Regenerate the final report figures:

```bash
python src/generate_visualization.py
```

Generated metrics are written to `outputs/`; generated figures are written to `reports/figures/`.

## Notes

The old weekly folders, numbered screenshots, temporary PowerPoint QA images, and generated helper scripts were moved to `_archive_before_github_cleanup/` instead of being permanently deleted. This directory is ignored by Git so the GitHub repository stays clean while the original files remain recoverable locally.

