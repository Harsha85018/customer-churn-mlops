"""
FastAPI service for churn prediction.

Loads the trained pipeline (preprocessor + XGBoost model) once at startup and
exposes a /predict endpoint with Pydantic-validated input and structured JSON
output, plus a /health endpoint for readiness checks.
"""

import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from schemas import CustomerFeatures, ChurnPrediction, HealthResponse

MODEL_PATH = os.getenv("MODEL_PATH", "models/churn_model.joblib")

# Simple in-memory holder so the loaded model is shared across requests.
ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model into memory.
    if os.path.exists(MODEL_PATH):
        ml_models["pipeline"] = joblib.load(MODEL_PATH)
    else:
        ml_models["pipeline"] = None
    yield
    # Runs once at shutdown: clean up.
    ml_models.clear()


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Serves churn risk predictions from a tuned XGBoost pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


def risk_tier(prob: float) -> str:
    """Bucket a churn probability into a business-facing risk tier."""
    if prob < 0.3:
        return "Low"
    elif prob < 0.6:
        return "Medium"
    return "High"


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=ml_models.get("pipeline") is not None,
    )


@app.post("/predict", response_model=ChurnPrediction)
def predict(features: CustomerFeatures):
    pipeline = ml_models.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Pydantic already validated the input; turn it into a one-row DataFrame
    # with the exact columns the preprocessor expects.
    input_df = pd.DataFrame([features.model_dump()])

    try:
        proba = pipeline.predict_proba(input_df)[:, 1][0]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")

    return ChurnPrediction(
        churn_probability=round(float(proba), 4),
        churn_prediction="Yes" if proba >= 0.5 else "No",
        risk_tier=risk_tier(proba),
    )


@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API — see /docs for usage"}