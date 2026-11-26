"""
Model training and serialization script for Customer Churn Prediction.
Includes model evaluation, provenance tracking, and metadata serialization.
"""

import os
import json
import logging
import datetime
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from src.pipeline import build_production_pipeline, NUMERICAL_FEATURES, CATEGORICAL_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_and_preprocess_data(data_path: str = "Customer_Churn_Data.xlsx") -> tuple:
    """Loads raw dataset, sanitizes TotalCharges, and splits into features and target."""
    logger.info(f"Loading data from {data_path}...")
    if data_path.endswith(".xlsx"):
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

    logger.info(f"Dataset successfully loaded. Features shape: {X.shape}, Target distribution: {y.value_counts().to_dict()}")
    return X, y

def train_and_save_model(data_path: str = "Customer_Churn_Data.xlsx", model_dir: str = "models") -> str:
    """Trains the tuned Random Forest pipeline and saves model artifact and metadata."""
    X, y = load_and_preprocess_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    logger.info(f"Training set: {X_train.shape[0]} rows, Test set: {X_test.shape[0]} rows.")
    pipeline = build_production_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    logger.info(f"Test Set Metrics: {metrics}")
    print("\nDetailed Test Set Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "churn_model.joblib")
    joblib.dump(pipeline, model_path)
    logger.info(f"Trained model serialized to {model_path}")

    # Enterprise metadata provenance tracking
    metadata = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_architecture": "ColumnTransformer + RandomForestClassifier",
        "hyperparameters": {
            "n_estimators": 200,
            "max_depth": 10,
            "min_samples_split": 5,
            "class_weight": "balanced",
            "random_state": 42,
        },
        "evaluation_metrics": metrics,
        "dataset_summary": {
            "total_records": len(X),
            "train_records": len(X_train),
            "test_records": len(X_test),
            "features_count": len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES),
        },
        "features": {
            "numerical": NUMERICAL_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
    }

    metadata_path = os.path.join(model_dir, "model_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Model metadata saved to {metadata_path}")

    return model_path

if __name__ == "__main__":
    train_and_save_model()
