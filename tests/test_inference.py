"""
Integration tests for model inference, batch scoring, and risk categorization.
"""

import unittest
import pandas as pd
from src.predict import ChurnPredictor, get_risk_category

class TestInference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictor = ChurnPredictor()

    def test_risk_category_bands(self):
        self.assertEqual(get_risk_category(0.10), "Low Risk")
        self.assertEqual(get_risk_category(0.299), "Low Risk")
        self.assertEqual(get_risk_category(0.30), "Medium Risk")
        self.assertEqual(get_risk_category(0.60), "Medium Risk")
        self.assertEqual(get_risk_category(0.601), "High Risk")
        self.assertEqual(get_risk_category(0.95), "High Risk")

    def test_single_customer_prediction(self):
        sample_customer = {
            "customerID": "9300-AGZNL",
            "gender": "Female",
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
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 94.00,
            "TotalCharges": 94.00,
        }

        results = self.predictor.predict(sample_customer, threshold=0.30)
        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertIn("churn_prediction", res)
        self.assertIn("churn_probability", res)
        self.assertTrue(0.0 <= res["churn_probability"] <= 1.0)
        self.assertEqual(res["risk_category"], "High Risk")
        self.assertEqual(res["churn_prediction"], 1)
        self.assertGreater(len(res["key_risk_factors"]), 0)

    def test_batch_dataframe_prediction(self):
        batch_df = pd.DataFrame([
            {
                "customerID": "CUST-1",
                "tenure": 1,
                "MonthlyCharges": 95.0,
                "TotalCharges": 95.0,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "TechSupport": "No",
            },
            {
                "customerID": "CUST-2",
                "tenure": 60,
                "MonthlyCharges": 20.0,
                "TotalCharges": 1200.0,
                "Contract": "Two year",
                "InternetService": "No",
                "TechSupport": "No internet service",
            },
        ])

        results = self.predictor.predict(batch_df, threshold=0.30)
        self.assertEqual(len(results), 2)
        self.assertGreater(results[0]["churn_probability"], results[1]["churn_probability"])
        self.assertEqual(results[1]["risk_category"], "Low Risk")

    def test_missing_features_fallback_resilience(self):
        sparse_customer = {
            "tenure": 2,
            "MonthlyCharges": 80.0,
        }
        try:
            results = self.predictor.predict(sparse_customer)
            self.assertEqual(len(results), 1)
            self.assertTrue(0.0 <= results[0]["churn_probability"] <= 1.0)
        except Exception as e:
            self.fail(f"Predictor failed when handling missing fields: {e}")

    def test_decision_threshold_boundaries(self):
        sample = {"tenure": 12, "MonthlyCharges": 70.0, "Contract": "Month-to-month"}
        
        # At threshold 0.0, all predictions should be churn (1)
        res_zero = self.predictor.predict(sample, threshold=0.0)[0]
        self.assertEqual(res_zero["churn_prediction"], 1)

        # At threshold 1.0, predictions should be retained (0) unless probability is exactly 1.0
        res_one = self.predictor.predict(sample, threshold=1.0)[0]
        self.assertEqual(res_one["churn_prediction"], 0)

if __name__ == "__main__":
    unittest.main()
