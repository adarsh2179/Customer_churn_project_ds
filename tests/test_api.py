"""
Integration tests for the FastAPI service endpoints.
"""

import unittest
from fastapi.testclient import TestClient
from app import app

class TestAPIEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "online")
        self.assertIn("endpoints", data)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["default_decision_threshold"], 0.30)

    def test_single_prediction_endpoint(self):
        payload = {
            "customerID": "TEST-1001",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2,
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
            "MonthlyCharges": 89.85,
            "TotalCharges": 179.70
        }
        response = self.client.post("/predict?threshold=0.30", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("churn_prediction", data)
        self.assertIn("churn_probability", data)
        self.assertIn("risk_category", data)
        self.assertIn("key_risk_factors", data)
        self.assertTrue(0.0 <= data["churn_probability"] <= 1.0)

    def test_batch_prediction_endpoint(self):
        payloads = [
            {
                "customerID": "BATCH-01",
                "tenure": 1,
                "MonthlyCharges": 90.0,
                "TotalCharges": 90.0,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
            },
            {
                "customerID": "BATCH-02",
                "tenure": 48,
                "MonthlyCharges": 25.0,
                "TotalCharges": 1200.0,
                "Contract": "Two year",
                "InternetService": "DSL",
            }
        ]
        response = self.client.post("/predict/batch?threshold=0.30", json=payloads)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data), 2)
        self.assertIn("churn_probability", data[0])
        self.assertIn("churn_probability", data[1])

    def test_retention_copilot_endpoint(self):
        payload = {
            "customerID": "TEST-COPILOT",
            "tenure": 3,
            "MonthlyCharges": 92.0,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "TechSupport": "No"
        }
        response = self.client.post("/retention-copilot", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("prediction_summary", data)
        self.assertIn("retention_plan", data)
        self.assertIn("executive_diagnosis", data["retention_plan"])
        self.assertIn("personalized_outreach_draft", data["retention_plan"])

    def test_invalid_payload_error_handling(self):
        # tenure expects an integer, sending an invalid string
        invalid_payload = {"tenure": "INVALID_STRING_VALUE"}
        response = self.client.post("/predict", json=invalid_payload)
        self.assertEqual(response.status_code, 422)

if __name__ == "__main__":
    unittest.main()
