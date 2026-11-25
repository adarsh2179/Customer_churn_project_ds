"""
Inference module for Customer Churn Prediction.
Provides prediction, probability scoring, and risk tier categorization.
"""

import os
import joblib
import pandas as pd
from typing import Dict, Any, Union, List

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "churn_model.joblib"
)

def get_risk_category(probability: float) -> str:
    """Classifies a predicted churn probability into an operational risk band."""
    if probability < 0.30:
        return "Low Risk"
    elif probability <= 0.60:
        return "Medium Risk"
    else:
        return "High Risk"

class ChurnPredictor:
    """Production predictor wrapper for scoring single or batch customer records."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run 'python -m src.train' first."
            )
        self.pipeline = joblib.load(model_path)

    def predict(
        self, customer_data: Union[Dict[str, Any], pd.DataFrame], threshold: float = 0.30
    ) -> List[Dict[str, Any]]:
        """
        Accepts a customer dictionary or DataFrame and returns predicted churn,
        churn probability, risk category, and key risk factors.
        """
        if isinstance(customer_data, dict):
            df = pd.DataFrame([customer_data])
        else:
            df = customer_data.copy()

        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

        probabilities = self.pipeline.predict_proba(df)[:, 1]

        results = []
        for idx, prob in enumerate(probabilities):
            row = df.iloc[idx]
            risk_factors = []

            if row.get("Contract") == "Month-to-month":
                risk_factors.append("Month-to-month contract (high switching velocity)")
            if float(row.get("tenure", 0)) <= 12:
                risk_factors.append(f"Early customer lifecycle ({row.get('tenure')} months tenure)")
            if row.get("PaymentMethod") == "Electronic check":
                risk_factors.append("Payment method friction (Electronic check)")
            if row.get("InternetService") == "Fiber optic" and row.get("TechSupport") != "Yes":
                risk_factors.append("Fiber optic subscription without TechSupport")
            if float(row.get("MonthlyCharges", 0)) >= 70:
                risk_factors.append(f"High monthly bill (${row.get('MonthlyCharges'):.2f})")

            results.append({
                "churn_prediction": int(prob >= threshold),
                "churn_probability": round(float(prob), 4),
                "risk_category": get_risk_category(prob),
                "operating_threshold": threshold,
                "key_risk_factors": risk_factors or ["Standard usage pattern"],
            })

        return results
