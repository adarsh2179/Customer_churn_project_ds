"""
Integration tests for model inference and risk prediction using Python's standard unittest.
"""

import unittest
from src.predict import ChurnPredictor

class TestInference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictor = ChurnPredictor()

    def test_churn_predictor_single_record(self):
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
        self.assertIn(res["risk_category"], ["Low Risk", "Medium Risk", "High Risk"])
        self.assertGreater(len(res["key_risk_factors"]), 0)

if __name__ == "__main__":
    unittest.main()
