"""
FastAPI Microservice for Customer Churn Prediction and Retention Intelligence.
Provides real-time scoring, risk tiering, and GenAI retention copilot recommendations.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import pandas as pd
from src.predict import ChurnPredictor
from src.retention_copilot import RetentionCopilot

app = FastAPI(
    title="Customer Churn & Retention Intelligence Service",
    description="Enterprise API providing real-time customer attrition probability scoring and GenAI retention copilots.",
    version="1.0.0",
)

class CustomerPayload(BaseModel):
    customerID: Optional[str] = "CUST-1001"
    gender: str = Field("Male", description="Customer gender: Male, Female")
    SeniorCitizen: int = Field(0, description="1 if Senior Citizen, else 0")
    Partner: str = Field("No", description="Yes or No")
    Dependents: str = Field("No", description="Yes or No")
    tenure: int = Field(2, description="Months customer has stayed with company")
    PhoneService: str = Field("Yes", description="Yes or No")
    MultipleLines: str = Field("No", description="Yes, No, No phone service")
    InternetService: str = Field("Fiber optic", description="DSL, Fiber optic, No")
    OnlineSecurity: str = Field("No", description="Yes, No, No internet service")
    OnlineBackup: str = Field("No", description="Yes, No, No internet service")
    DeviceProtection: str = Field("No", description="Yes, No, No internet service")
    TechSupport: str = Field("No", description="Yes, No, No internet service")
    StreamingTV: str = Field("Yes", description="Yes, No, No internet service")
    StreamingMovies: str = Field("Yes", description="Yes, No, No internet service")
    Contract: str = Field("Month-to-month", description="Month-to-month, One year, Two year")
    PaperlessBilling: str = Field("Yes", description="Yes or No")
    PaymentMethod: str = Field("Electronic check", description="Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)")
    MonthlyCharges: float = Field(89.85, description="Monthly amount charged to customer")
    TotalCharges: float = Field(179.70, description="Total cumulative amount charged to customer")

# Lazy-loaded predictor
predictor = None
copilot = RetentionCopilot()

def get_predictor():
    global predictor
    if predictor is None:
        predictor = ChurnPredictor()
    return predictor

@app.get("/")
def root():
    return {
        "service": "Customer Churn Prediction API",
        "status": "online",
        "version": "1.0.0",
        "endpoints": {
            "predict": "POST /predict",
            "retention_copilot": "POST /retention-copilot",
            "docs": "/docs"
        }
    }

@app.post("/predict")
def predict_churn(payload: CustomerPayload, threshold: float = 0.30):
    try:
        engine = get_predictor()
        result = engine.predict(payload.dict(), threshold=threshold)
        return result[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retention-copilot")
def run_retention_copilot(payload: CustomerPayload):
    try:
        engine = get_predictor()
        pred = engine.predict(payload.dict(), threshold=0.30)[0]
        prob = pred["churn_probability"]
        copilot_plan = copilot.generate_retention_plan(payload.dict(), prob)
        return {
            "prediction_summary": pred,
            "retention_plan": copilot_plan
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
