"""
Model training and serialization script for Customer Churn Prediction.
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from src.pipeline import build_production_pipeline, NUMERICAL_FEATURES, CATEGORICAL_FEATURES

def load_and_preprocess_data(data_path: str = "Customer_Churn_Data.xlsx") -> tuple:
    """Loads raw dataset, sanitizes TotalCharges, and splits into features and target."""
    if data_path.endswith(".xlsx"):
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

    return X, y

def train_and_save_model(data_path: str = "Customer_Churn_Data.xlsx", model_dir: str = "models") -> str:
    """Trains the tuned Random Forest pipeline and saves the model artifact."""
    X, y = load_and_preprocess_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = build_production_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print("Test Set Performance:")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "churn_model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Trained model serialized to {model_path}")
    return model_path

if __name__ == "__main__":
    train_and_save_model()
