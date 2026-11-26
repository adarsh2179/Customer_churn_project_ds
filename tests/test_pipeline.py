"""
Unit tests for data pipeline and feature transformation using Python's standard unittest library.
"""

import unittest
import numpy as np
import pandas as pd
from src.pipeline import (
    build_production_pipeline,
    build_preprocessor,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)

class TestPipeline(unittest.TestCase):

    def setUp(self):
        self.preprocessor = build_preprocessor()
        self.pipeline = build_production_pipeline()

    def test_feature_list_definitions(self):
        self.assertEqual(len(NUMERICAL_FEATURES), 4)
        self.assertEqual(len(CATEGORICAL_FEATURES), 15)
        self.assertIn("MonthlyCharges", NUMERICAL_FEATURES)
        self.assertIn("Contract", CATEGORICAL_FEATURES)

    def test_pipeline_architecture_components(self):
        self.assertIn("preprocessor", self.pipeline.named_steps)
        self.assertIn("model", self.pipeline.named_steps)

    def test_preprocessor_fitting_and_transformation(self):
        sample_df = pd.DataFrame({
            "SeniorCitizen": [0, 1],
            "tenure": [12, 48],
            "MonthlyCharges": [50.0, 95.0],
            "TotalCharges": [600.0, 4560.0],
            "gender": ["Male", "Female"],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "Yes"],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "Yes"],
            "InternetService": ["DSL", "Fiber optic"],
            "OnlineSecurity": ["Yes", "No"],
            "OnlineBackup": ["No", "Yes"],
            "DeviceProtection": ["No", "Yes"],
            "TechSupport": ["Yes", "No"],
            "StreamingTV": ["No", "Yes"],
            "StreamingMovies": ["No", "Yes"],
            "Contract": ["Month-to-month", "Two year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Credit card (automatic)"],
        })

        self.preprocessor.fit(sample_df)
        transformed = self.preprocessor.transform(sample_df)
        self.assertEqual(transformed.shape[0], 2)
        self.assertGreater(transformed.shape[1], 15)

    def test_unknown_categorical_values_resilience(self):
        """Validates that OneHotEncoder with handle_unknown='ignore' does not crash on novel categories."""
        train_df = pd.DataFrame({
            "SeniorCitizen": [0],
            "tenure": [12],
            "MonthlyCharges": [50.0],
            "TotalCharges": [600.0],
            "gender": ["Male"],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "PhoneService": ["Yes"],
            "MultipleLines": ["No"],
            "InternetService": ["DSL"],
            "OnlineSecurity": ["Yes"],
            "OnlineBackup": ["No"],
            "DeviceProtection": ["No"],
            "TechSupport": ["Yes"],
            "StreamingTV": ["No"],
            "StreamingMovies": ["No"],
            "Contract": ["Month-to-month"],
            "PaperlessBilling": ["Yes"],
            "PaymentMethod": ["Electronic check"],
        })

        test_df = train_df.copy()
        test_df["InternetService"] = "Satellite (Novel)"
        test_df["PaymentMethod"] = "Crypto (Novel)"

        self.preprocessor.fit(train_df)
        try:
            transformed = self.preprocessor.transform(test_df)
            self.assertEqual(transformed.shape[0], 1)
        except Exception as e:
            self.fail(f"Preprocessor crashed on novel categorical values: {e}")

if __name__ == "__main__":
    unittest.main()
