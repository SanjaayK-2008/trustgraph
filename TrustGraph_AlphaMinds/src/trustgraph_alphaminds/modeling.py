"""Training utilities for the transaction fraud-detection baseline."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["amount", "hour"]
CATEGORICAL_FEATURES = ["merchant_category", "country"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "is_fraud"
REQUIRED_COLUMNS = ["transaction_id", *FEATURE_COLUMNS, TARGET_COLUMN]


def train_model(data: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Fit a baseline classifier and return its holdout metrics."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    selected = data[REQUIRED_COLUMNS]
    if selected.isnull().any().any():
        raise ValueError("Training data contains missing values in required columns.")

    labels = data[TARGET_COLUMN]
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{TARGET_COLUMN} values must be 0 or 1.")
    if labels.nunique() != 2 or labels.value_counts().min() < 2:
        raise ValueError("Training data must contain at least two examples of each class.")

    features = data[FEATURE_COLUMNS]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels.astype(int),
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ]
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }
    return model, metrics
