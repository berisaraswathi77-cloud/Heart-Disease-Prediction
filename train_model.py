"""
Heart Disease Prediction - Model Training & Evaluation Pipeline
----------------------------------------------------------------
This script:
1. Loads and inspects the Kaggle Heart Failure Prediction Dataset (dataset/heart.csv).
2. Builds a leak-free Scikit-learn preprocessing pipeline:
   - Treats physiologically impossible 0 values in RestingBP and Cholesterol as missing
     and imputes them using the training-set median.
   - Standardizes numerical features with StandardScaler.
   - One-hot encodes categorical features with OneHotEncoder.
3. Splits the data into stratified training (80%) and testing (20%) sets.
4. Trains both Logistic Regression and Random Forest classifiers.
5. Evaluates both models using Accuracy, Precision, Recall, F1-score, ROC-AUC,
   5-fold stratified cross-validation, and Confusion Matrix.
6. Selects the better-performing model based on test F1-score (with Recall and ROC-AUC
   as tie-breakers) and saves the complete fitted Pipeline using Joblib.
7. Saves real evaluation metrics and dataset statistics to model/model_metrics.json
   so the Flask dashboard displays genuine, dynamically computed results.

Usage:
    python train_model.py
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "heart.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_OUTPUT_PATH = MODEL_DIR / "heart_disease_pipeline.joblib"
METRICS_OUTPUT_PATH = MODEL_DIR / "model_metrics.json"

TARGET_COLUMN = "HeartDisease"

# Explicit feature groups based on inspecting dataset/heart.csv
# RestingBP and Cholesterol contain physiologically impossible 0 values in the raw CSV,
# so they get a dedicated pipeline that treats 0 as missing and imputes the median.
ZERO_AS_MISSING_FEATURES = ["RestingBP", "Cholesterol"]
OTHER_NUMERIC_FEATURES = ["Age", "FastingBS", "MaxHR", "Oldpeak"]
NUMERIC_FEATURES = ZERO_AS_MISSING_FEATURES + OTHER_NUMERIC_FEATURES

CATEGORICAL_FEATURES = [
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope",
]

ALL_FEATURES = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2


# ---------------------------------------------------------------------------
# Step 1: Load & Inspect Dataset
# ---------------------------------------------------------------------------
def load_and_inspect_dataset(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load heart.csv, verify required columns, and print a clear summary."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Please place heart.csv inside the 'dataset/' folder."
        )

    df = pd.read_csv(path)

    # Validate that every expected feature and target column is present
    required_columns = set(ALL_FEATURES + [TARGET_COLUMN])
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    # Remove exact duplicate rows if any exist
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    null_counts = {col: int(count) for col, count in df.isnull().sum().items()}
    zero_resting_bp = int((df["RestingBP"] == 0).sum())
    zero_cholesterol = int((df["Cholesterol"] == 0).sum())
    negative_oldpeak = int((df["Oldpeak"] < 0).sum())
    class_counts = {
        str(int(cls)): int(count)
        for cls, count in df[TARGET_COLUMN].value_counts().sort_index().items()
    }

    print("=" * 68)
    print("DATASET INSPECTION SUMMARY")
    print("=" * 68)
    print(f"Source file        : {path}")
    print(f"Shape              : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns            : {list(df.columns)}")
    print(f"Duplicate rows     : {duplicate_count}")
    print(f"Missing (NaN) vals : {sum(null_counts.values())}")
    print(f"RestingBP == 0     : {zero_resting_bp} (treated as missing -> median imputed)")
    print(f"Cholesterol == 0   : {zero_cholesterol} (treated as missing -> median imputed)")
    print(f"Oldpeak < 0        : {negative_oldpeak} (retained as valid ST elevation values)")
    print(
        f"Target balance     : Class 0 (No Disease) = {class_counts.get('0', 0)}, "
        f"Class 1 (Heart Disease) = {class_counts.get('1', 0)}"
    )
    print("\nCategorical value counts:")
    for col in CATEGORICAL_FEATURES:
        counts = df[col].value_counts().to_dict()
        print(f"  - {col}: {counts}")
    print("=" * 68)

    dataset_summary = {
        "total_records": int(len(df)),
        "feature_count": int(len(ALL_FEATURES)),
        "duplicate_rows_removed": duplicate_count,
        "missing_values_raw": int(sum(null_counts.values())),
        "zero_resting_bp_imputed": zero_resting_bp,
        "zero_cholesterol_imputed": zero_cholesterol,
        "negative_oldpeak_retained": negative_oldpeak,
        "class_distribution": {
            "no_disease": class_counts.get("0", 0),
            "heart_disease": class_counts.get("1", 0),
        },
        "categorical_categories": {
            col: sorted(df[col].dropna().astype(str).unique().tolist())
            for col in CATEGORICAL_FEATURES
        },
    }

    return df, dataset_summary


# ---------------------------------------------------------------------------
# Step 2: Build Preprocessing Pipeline
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    Create a leak-free ColumnTransformer that handles imputation, scaling,
    and one-hot encoding identically during training and web prediction.
    """
    # Pipeline for RestingBP & Cholesterol: replace 0 with median (fitted on train only)
    zero_imputed_numeric_pipeline = Pipeline(
        steps=[
            ("zero_imputer", SimpleImputer(missing_values=0, strategy="median")),
            ("nan_imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Pipeline for remaining numeric features
    standard_numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Pipeline for categorical features
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("zero_imputed_num", zero_imputed_numeric_pipeline, ZERO_AS_MISSING_FEATURES),
            ("num", standard_numeric_pipeline, OTHER_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


# ---------------------------------------------------------------------------
# Step 3: Build Candidate Models
# ---------------------------------------------------------------------------
def build_candidate_models() -> dict[str, Pipeline]:
    """Define Logistic Regression and Random Forest pipelines for comparison."""
    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    return models


# ---------------------------------------------------------------------------
# Step 4: Evaluate Models & Select Winner
# ---------------------------------------------------------------------------
def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Fit a pipeline, compute test & cross-validation metrics, and print report."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1")
    cv_acc_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    # Fit on full training split
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_proba))
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    print(f"\n--- {name} ---")
    print(f"Accuracy    : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision   : {prec:.4f} ({prec * 100:.2f}%)")
    print(f"Recall      : {rec:.4f} ({rec * 100:.2f}%)")
    print(f"F1-Score    : {f1:.4f} ({f1 * 100:.2f}%)")
    print(f"ROC-AUC     : {roc_auc:.4f} ({roc_auc * 100:.2f}%)")
    print(f"5-Fold CV F1: {cv_f1_scores.mean():.4f} (+/- {cv_f1_scores.std():.4f})")
    print(f"5-Fold CV Ac: {cv_acc_scores.mean():.4f} (+/- {cv_acc_scores.std():.4f})")
    print(f"Confusion Matrix [TN={tn}, FP={fp}; FN={fn}, TP={tp}]")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Heart Disease (0)", "Heart Disease (1)"],
            digits=4,
        )
    )

    return {
        "name": name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "cv_f1_mean": round(float(cv_f1_scores.mean()), 4),
        "cv_f1_std": round(float(cv_f1_scores.std()), 4),
        "cv_accuracy_mean": round(float(cv_acc_scores.mean()), 4),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "test_samples": int(len(y_test)),
    }


def extract_top_feature_drivers(pipeline: Pipeline, top_n: int = 8) -> list[dict]:
    """Extract top influential features from the winning model for transparency."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    # Clean transformer prefixes for display
    clean_names = [
        name.replace("zero_imputed_num__", "")
        .replace("num__", "")
        .replace("cat__", "")
        for name in feature_names
    ]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        ranked = sorted(
            zip(clean_names, importances),
            key=lambda item: item[1],
            reverse=True,
        )[:top_n]
        return [
            {
                "feature": fname,
                "score": round(float(val), 4),
                "type": "importance",
            }
            for fname, val in ranked
        ]

    if hasattr(classifier, "coef_"):
        coefs = classifier.coef_[0]
        ranked = sorted(
            zip(clean_names, coefs),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_n]
        return [
            {
                "feature": fname,
                "score": round(float(val), 4),
                "type": "coefficient",
            }
            for fname, val in ranked
        ]

    return []


# ---------------------------------------------------------------------------
# Main Training Workflow
# ---------------------------------------------------------------------------
def main() -> None:
    df, dataset_summary = load_and_inspect_dataset(DATASET_PATH)

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # Stratified split keeps target class proportions consistent across train & test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(
        f"\nTrain/Test split   : {len(X_train)} training samples (80%) | "
        f"{len(X_test)} testing samples (20%)"
    )

    # Train and evaluate both candidate models
    candidate_models = build_candidate_models()
    model_results: dict[str, dict] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, pipeline in candidate_models.items():
        metrics = evaluate_model(model_name, pipeline, X_train, y_train, X_test, y_test)
        model_results[model_name] = metrics
        fitted_pipelines[model_name] = pipeline

    # Select best model by test F1-score, breaking ties by Recall then ROC-AUC
    best_model_name = max(
        model_results.keys(),
        key=lambda name: (
            model_results[name]["f1_score"],
            model_results[name]["recall"],
            model_results[name]["roc_auc"],
        ),
    )
    best_pipeline = fitted_pipelines[best_model_name]
    best_metrics = model_results[best_model_name]

    selection_criterion = (
        "Selected using highest test F1-Score (balancing precision and recall for "
        "heart disease risk screening), with Recall and ROC-AUC as tie-breakers."
    )

    # Ensure output directory exists
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save complete preprocessing + model pipeline using Joblib
    joblib.dump(best_pipeline, MODEL_OUTPUT_PATH)

    # Compute top feature drivers from the winning pipeline
    top_features = extract_top_feature_drivers(best_pipeline, top_n=8)

    # Save authentic evaluation metadata to JSON for the Flask web application
    metadata = {
        "selected_model": best_model_name,
        "selection_criterion": selection_criterion,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "random_state": RANDOM_STATE,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_size_ratio": TEST_SIZE,
        "features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "zero_as_missing_features": ZERO_AS_MISSING_FEATURES,
        "dataset_summary": dataset_summary,
        "best_model_metrics": best_metrics,
        "model_comparison": list(model_results.values()),
        "top_features": top_features,
    }

    with METRICS_OUTPUT_PATH.open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    print("=" * 68)
    print(f"WINNER SELECTED    : {best_model_name}")
    print(
        f"Test Metrics       : Accuracy={best_metrics['accuracy'] * 100:.2f}%, "
        f"Precision={best_metrics['precision'] * 100:.2f}%, "
        f"Recall={best_metrics['recall'] * 100:.2f}%, "
        f"F1={best_metrics['f1_score'] * 100:.2f}%, "
        f"ROC-AUC={best_metrics['roc_auc'] * 100:.2f}%"
    )
    print(f"Pipeline saved to  : {MODEL_OUTPUT_PATH}")
    print(f"Metrics saved to   : {METRICS_OUTPUT_PATH}")
    print("=" * 68)


if __name__ == "__main__":
    main()
