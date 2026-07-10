"""
Tests for the churn prediction API.

Uses FastAPI's TestClient, which runs the app in-process (no live server
needed). The client is used as a context manager so the lifespan startup
event fires and the model actually loads before tests run.
"""

import os
import sys

# Make the api/ modules importable and point the app at the trained model.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
os.environ.setdefault("MODEL_PATH", os.path.join(
    os.path.dirname(__file__), "..", "models", "churn_model.joblib"
))

import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture
def client():
    # The context manager triggers startup/shutdown events (loads the model).
    with TestClient(app) as c:
        yield c


VALID_PAYLOAD = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_valid_payload(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in ("Yes", "No")
    assert body["risk_tier"] in ("Low", "Medium", "High")


def test_loyal_customer_lower_risk(client):
    """A long-tenure, two-year-contract customer should score lower churn
    risk than a new month-to-month one. Checks the model behaves sensibly."""
    loyal = dict(VALID_PAYLOAD)
    loyal.update({
        "tenure": 65, "Contract": "Two year",
        "PaymentMethod": "Bank transfer (automatic)",
    })
    new_risk = client.post("/predict", json=VALID_PAYLOAD).json()["churn_probability"]
    loyal_risk = client.post("/predict", json=loyal).json()["churn_probability"]
    assert loyal_risk < new_risk


def test_rejects_invalid_gender(client):
    bad = dict(VALID_PAYLOAD)
    bad["gender"] = "Femail"
    assert client.post("/predict", json=bad).status_code == 422


def test_rejects_negative_tenure(client):
    bad = dict(VALID_PAYLOAD)
    bad["tenure"] = -5
    assert client.post("/predict", json=bad).status_code == 422


def test_rejects_missing_fields(client):
    assert client.post("/predict", json={"gender": "Female"}).status_code == 422