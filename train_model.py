"""
AI Predictive Maintenance System - Model Training & Evaluation Script

This script loads the official UCI AI4I 2020 dataset, validates the schema,
builds leak-free Scikit-learn preprocessing + model pipelines, trains and
compares three classifiers (Logistic Regression, Decision Tree, Random Forest),
selects the best model based on failure-class F1-score (with Recall and ROC-AUC
as tie-breakers), and saves both the trained pipeline and real evaluation metrics.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Project paths (relative to this file so they work cleanly on Windows/etc.)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
MODEL_PATH = BASE_DIR / "models" / "maintenance_model.joblib"
METRICS_PATH = BASE_DIR / "reports" / "model_metrics.json"

# Column definitions
TARGET_COL = "Machine failure"
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Explicitly excluded to prevent identifier noise and target leakage
EXCLUDED_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_and_validate_dataset(path: Path) -> pd.DataFrame:
    """Load the CSV dataset and verify required columns exist."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please download the UCI AI4I 2020 dataset and place it at data/ai4i2020.csv."
        )

    df = pd.read_csv(path)
    required_cols = set(FEATURE_COLS + [TARGET_COL])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    return df


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real descriptive statistics from the full dataset for dashboard display."""
    target_counts = df[TARGET_COL].value_counts().sort_index()
    no_failure_count = int(target_counts.get(0, 0))
    failure_count = int(target_counts.get(1, 0))
    total_records = int(len(df))

    type_breakdown = {}
    for machine_type, group in df.groupby("Type", observed=False):
        t_total = int(len(group))
        t_fail = int(group[TARGET_COL].sum())
        type_breakdown[str(machine_type)] = {
            "total": t_total,
            "failures": t_fail,
            "no_failures": t_total - t_fail,
            "failure_rate_pct": round((t_fail / t_total) * 100, 2) if t_total else 0.0,
        }

    feature_ranges = {}
    for col in NUMERIC_FEATURES:
        series = df[col]
        feature_ranges[col] = {
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "std": round(float(series.std()), 2),
        }

    return {
        "total_records": total_records,
        "no_failure_count": no_failure_count,
        "failure_count": failure_count,
        "failure_rate_pct": round((failure_count / total_records) * 100, 2),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(df.duplicated(subset=FEATURE_COLS).sum()),
        "input_features": FEATURE_COLS,
        "excluded_columns": [col for col in EXCLUDED_COLS if col in df.columns],
        "type_breakdown": type_breakdown,
        "feature_ranges": feature_ranges,
        "machine_types": sorted(df["Type"].dropna().unique().tolist()),
    }


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for categorical encoding and numeric scaling."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_models() -> dict[str, Any]:
    """Define the three baseline classifiers with class_weight='balanced'."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def extract_feature_importance(pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract clean, human-readable feature importances (or |coefficients|)."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("cat__", "").replace("num__", "") for name in raw_names
    ]

    if hasattr(classifier, "feature_importances_"):
        values = np.asarray(classifier.feature_importances_, dtype=float)
        importance_type = "Gini Importance"
    elif hasattr(classifier, "coef_"):
        values = np.abs(np.asarray(classifier.coef_[0], dtype=float))
        total = values.sum()
        if total > 0:
            values = values / total
        importance_type = "Normalized |Coefficient|"
    else:
        return []

    items = [
        {
            "feature": feature,
            "importance": round(float(val), 6),
            "type": importance_type,
        }
        for feature, val in zip(clean_names, values)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    # Round ROC points slightly to keep JSON compact while preserving exact curve shape
    roc_points = {
        "fpr": [round(float(x), 5) for x in fpr],
        "tpr": [round(float(y), 5) for y in tpr],
    }

    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "roc_curve": roc_points,
        "feature_importance": extract_feature_importance(pipeline),
    }


def select_best_model(results: dict[str, dict[str, Any]]) -> str:
    """
    Select the final model primarily by failure-class F1-score.
    Tie-breakers: failure-class Recall, then ROC-AUC.
    """
    return max(
        results.keys(),
        key=lambda model_name: (
            results[model_name]["f1_score"],
            results[model_name]["recall"],
            results[model_name]["roc_auc"],
        ),
    )


def print_comparison_table(results: dict[str, dict[str, Any]], best_name: str) -> None:
    """Print a readable model comparison summary to the terminal."""
    print("\n=== MODEL COMPARISON (Held-Out 20% Test Set) ===")
    header = f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1-Score':>9} {'ROC-AUC':>8}"
    print(header)
    print("-" * len(header))
    for name, metrics in results.items():
        marker = "  <-- SELECTED" if name == best_name else ""
        print(
            f"{name:<22} "
            f"{metrics['accuracy']:>9.4f} "
            f"{metrics['precision']:>10.4f} "
            f"{metrics['recall']:>8.4f} "
            f"{metrics['f1_score']:>9.4f} "
            f"{metrics['roc_auc']:>8.4f}"
            f"{marker}"
        )


def main() -> None:
    print("Loading dataset from:", DATA_PATH)
    df = load_and_validate_dataset(DATA_PATH)
    dataset_summary = compute_dataset_summary(df)

    print(
        f"Records: {dataset_summary['total_records']} | "
        f"No Failure: {dataset_summary['no_failure_count']} | "
        f"Failure: {dataset_summary['failure_count']} "
        f"({dataset_summary['failure_rate_pct']}%)"
    )
    print("Excluded columns (leakage prevention):", dataset_summary["excluded_columns"])
    print(
        f"Missing values: {dataset_summary['missing_values_total']} | "
        f"Duplicate rows: {dataset_summary['duplicate_rows']}"
    )

    # Strictly keep only the 6 permitted input features
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()

    # Stratified 80:20 split ensures identical class ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(
        f"Train size: {len(X_train)} (failures: {int(y_train.sum())}) | "
        f"Test size: {len(X_test)} (failures: {int(y_test.sum())})"
    )

    candidate_models = get_candidate_models()
    fitted_pipelines: dict[str, Pipeline] = {}
    evaluation_results: dict[str, dict[str, Any]] = {}

    for name, classifier in candidate_models.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        evaluation_results[name] = evaluate_model(name, pipeline, X_test, y_test)
        cm = evaluation_results[name]["confusion_matrix"]
        print(f"  Confusion Matrix [[TN, FP], [FN, TP]]: {cm}")

    best_model_name = select_best_model(evaluation_results)
    best_pipeline = fitted_pipelines[best_model_name]
    print_comparison_table(evaluation_results, best_model_name)

    # Save complete preprocessing + classifier pipeline
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nSaved final pipeline ({best_model_name}) to: {MODEL_PATH}")

    # Save genuine evaluation metadata for the Streamlit dashboard
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "train_failures": int(y_train.sum()),
        "test_failures": int(y_test.sum()),
        "prediction_threshold": 0.50,
        "selection_criterion": (
            "Highest failure-class F1-score on the held-out stratified 20% test set "
            "(tie-breakers: failure-class Recall, then ROC-AUC)."
        ),
        "selected_model": best_model_name,
        "dataset": dataset_summary,
        "models": evaluation_results,
    }
    METRICS_PATH.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"Saved evaluation metrics to: {METRICS_PATH}")

    # Quick reload verification
    reloaded = joblib.load(MODEL_PATH)
    sample = X_test.iloc[[0]]
    sample_pred = int(reloaded.predict(sample)[0])
    sample_proba = reloaded.predict_proba(sample)[0]
    print(
        f"Reload check OK -> sample prediction={sample_pred}, "
        f"probs=[No Failure: {sample_proba[0]:.4f}, Failure: {sample_proba[1]:.4f}]"
    )


if __name__ == "__main__":
    main()
