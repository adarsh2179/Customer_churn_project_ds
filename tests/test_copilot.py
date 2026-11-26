"""
Unit tests for the GenAI Retention Copilot module.
"""

import unittest
from src.retention_copilot import RetentionCopilot

class TestRetentionCopilot(unittest.TestCase):

    def setUp(self):
        self.copilot = RetentionCopilot()

    def test_high_risk_customer_plan(self):
        profile = {
            "customerID": "HIGH-RISK-01",
            "tenure": 2,
            "MonthlyCharges": 94.0,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "TechSupport": "No",
        }
        plan = self.copilot.generate_retention_plan(profile, churn_prob=0.85)

        self.assertEqual(plan["customer_id"], "HIGH-RISK-01")
        self.assertEqual(plan["churn_probability"], 0.85)
        self.assertGreater(plan["estimated_clv"], 1000.0)
        self.assertGreaterEqual(plan["max_allowable_incentive_usd"], 25.0)
        self.assertIn("12-month contract renewal incentive", plan["recommended_retention_action"])
        self.assertIn("Subject:", plan["personalized_outreach_draft"])

    def test_low_risk_customer_plan(self):
        profile = {
            "customerID": "LOYAL-01",
            "tenure": 60,
            "MonthlyCharges": 25.0,
            "Contract": "Two year",
            "InternetService": "DSL",
            "TechSupport": "Yes",
        }
        plan = self.copilot.generate_retention_plan(profile, churn_prob=0.08)

        self.assertEqual(plan["customer_id"], "LOYAL-01")
        self.assertIn("standard relationship cadence", plan["recommended_retention_action"])
        self.assertIn("Thank you for your continued partnership", plan["personalized_outreach_draft"])

    def test_zero_tenure_boundary_safety(self):
        profile = {
            "customerID": "NEW-01",
            "tenure": 0,
            "MonthlyCharges": 50.0,
            "Contract": "Month-to-month",
        }
        try:
            plan = self.copilot.generate_retention_plan(profile, churn_prob=0.50)
            self.assertGreater(plan["estimated_clv"], 0)
        except Exception as e:
            self.fail(f"Copilot crashed on zero tenure: {e}")

if __name__ == "__main__":
    unittest.main()
