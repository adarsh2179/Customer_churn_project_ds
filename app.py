"""
FastAPI Microservice for Customer Churn Prediction and Retention Intelligence.
Provides real-time scoring, batch predictions, health checks, and GenAI retention copilots.
"""

import time
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from src.predict import ChurnPredictor
from src.retention_copilot import RetentionCopilot

app = FastAPI(
    title="Customer Churn & Retention Intelligence Service",
    description="Enterprise API providing real-time customer attrition probability scoring and GenAI retention copilots.",
    version="1.0.0",
)

START_TIME = time.time()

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

class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    risk_category: str
    operating_threshold: float
    key_risk_factors: List[str]

# Lazy-loaded predictor
predictor = None
copilot = RetentionCopilot()

def get_predictor() -> ChurnPredictor:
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
            "health": "GET /health",
            "predict_single": "POST /predict",
            "predict_batch": "POST /predict/batch",
            "retention_copilot": "POST /retention-copilot",
            "docs": "/docs"
        }
    }

@app.get("/health")
def health_check():
    engine_loaded = False
    try:
        get_predictor()
        engine_loaded = True
    except Exception:
        pass

    return {
        "status": "healthy" if engine_loaded else "degraded",
        "uptime_seconds": round(time.time() - START_TIME, 2),
        "model_loaded": engine_loaded,
        "default_decision_threshold": 0.30,
        "api_version": "1.0.0",
    }

def to_dict(payload: BaseModel) -> Dict[str, Any]:
    return payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()

@app.post("/predict", response_model=PredictionResponse)
def predict_churn(payload: CustomerPayload, threshold: float = Query(0.30, ge=0.0, le=1.0)):
    try:
        engine = get_predictor()
        result = engine.predict(to_dict(payload), threshold=threshold)
        return result[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_churn_batch(payloads: List[CustomerPayload], threshold: float = Query(0.30, ge=0.0, le=1.0)):
    if not payloads:
        raise HTTPException(status_code=400, detail="Empty payload list received.")
    try:
        engine = get_predictor()
        data = [to_dict(p) for p in payloads]
        return engine.predict(data, threshold=threshold)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retention-copilot")
def run_retention_copilot(payload: CustomerPayload):
    try:
        engine = get_predictor()
        p_dict = to_dict(payload)
        pred = engine.predict(p_dict, threshold=0.30)[0]
        prob = pred["churn_probability"]
        copilot_plan = copilot.generate_retention_plan(p_dict, prob)
        return {
            "prediction_summary": pred,
            "retention_plan": copilot_plan
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
