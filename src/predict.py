"""
Inference module for Customer Churn Prediction.
Provides prediction, probability scoring, risk tier categorization, and CLI batch scoring.
"""

import os
import logging
import argparse
import joblib
import pandas as pd
from typing import Dict, Any, Union, List
from src.pipeline import NUMERICAL_FEATURES, CATEGORICAL_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "churn_model.joblib"
)

# Standard domain defaults for missing input fields
FEATURE_DEFAULTS = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.0,
    "TotalCharges": 65.0,
}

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
        self.model_path = model_path
        self.pipeline = joblib.load(model_path)
        logger.info(f"Loaded production model artifact from {model_path}")

    def _prepare_dataframe(self, customer_data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> pd.DataFrame:
        """Validates and prepares input features with domain defaults for missing columns."""
        if isinstance(customer_data, dict):
            df = pd.DataFrame([customer_data])
        elif isinstance(customer_data, list):
            df = pd.DataFrame(customer_data)
        else:
            df = customer_data.copy()

        # Fill missing features with standard defaults
        for col, default_val in FEATURE_DEFAULTS.items():
            if col not in df.columns:
                df[col] = default_val
            else:
                df[col] = df[col].fillna(default_val)

        # Sanitize continuous fields
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

        return df

    def predict(
        self, customer_data: Union[Dict[str, Any], pd.DataFrame], threshold: float = 0.30
    ) -> List[Dict[str, Any]]:
        """
        Accepts a customer dictionary or DataFrame and returns predicted churn,
        churn probability, risk category, and key risk factors.
        """
        df = self._prepare_dataframe(customer_data)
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
                risk_factors.append(f"High monthly bill (${float(row.get('MonthlyCharges', 0)):.2f})")

            results.append({
                "churn_prediction": int(prob >= threshold),
                "churn_probability": round(float(prob), 4),
                "risk_category": get_risk_category(prob),
                "operating_threshold": threshold,
                "key_risk_factors": risk_factors or ["Standard usage pattern"],
            })

        return results

def main():
    """CLI entry point for batch scoring customer records from a CSV file."""
    parser = argparse.ArgumentParser(description="Batch score customer churn probabilities.")
    parser.add_argument("--input", "-i", required=True, help="Path to input CSV file.")
    parser.add_argument("--output", "-o", default="predictions.csv", help="Path to output CSV file.")
    parser.add_argument("--threshold", "-t", type=float, default=0.30, help="Operational decision threshold.")
    args = parser.parse_args()

    predictor = ChurnPredictor()
    df_in = pd.read_csv(args.input)
    predictions = predictor.predict(df_in, threshold=args.threshold)
    
    pred_df = pd.DataFrame(predictions)
    out_df = pd.concat([df_in.reset_index(drop=True), pred_df], axis=1)
    out_df.to_csv(args.output, index=False)
    print(f"Scored {len(out_df)} records. Saved to {args.output}")

if __name__ == "__main__":
    main()
