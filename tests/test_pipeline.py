"""
Unit tests for data pipeline and GenAI retention copilot using Python's standard unittest library.
"""

import unittest
from src.pipeline import build_production_pipeline
from src.predict import get_risk_category
from src.retention_copilot import RetentionCopilot

class TestPipelineAndCopilot(unittest.TestCase):

    def test_risk_category_bands(self):
        self.assertEqual(get_risk_category(0.15), "Low Risk")
        self.assertEqual(get_risk_category(0.35), "Medium Risk")
        self.assertEqual(get_risk_category(0.75), "High Risk")

    def test_pipeline_instantiation(self):
        pipeline = build_production_pipeline()
        self.assertIn("preprocessor", pipeline.named_steps)
        self.assertIn("model", pipeline.named_steps)

    def test_retention_copilot_generation(self):
        copilot = RetentionCopilot()
        profile = {
            "customerID": "TEST-1234",
            "tenure": 2,
            "MonthlyCharges": 85.50,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "TechSupport": "No",
        }
        plan = copilot.generate_retention_plan(profile, churn_prob=0.72)
        self.assertEqual(plan["customer_id"], "TEST-1234")
        self.assertEqual(plan["churn_probability"], 0.72)
        self.assertGreater(plan["max_allowable_incentive_usd"], 0)
        self.assertIn("Subject:", plan["personalized_outreach_draft"])

if __name__ == "__main__":
    unittest.main()
