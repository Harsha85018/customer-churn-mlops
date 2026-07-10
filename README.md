# Customer Churn Prediction — MLOps Pipeline

An end-to-end MLOps pipeline that predicts customer churn from the IBM Telco
dataset. It covers the full lifecycle: automated preprocessing, hyperparameter
tuning with Optuna, experiment tracking with MLflow, model serving through a
FastAPI REST API with input validation, Docker containerization, and a
GitHub Actions CI/CD pipeline for automated testing and scheduled retraining.

## Overview

The pipeline trains an XGBoost classifier to estimate the probability that a
telecom customer will churn. Hyperparameters are tuned with an Optuna study
(optimizing validation AUC), every trial is logged to MLflow, and the best
configuration is retrained on the full training set and evaluated once on a
held-out test set. The trained pipeline is served via FastAPI and packaged in
a Docker image. CI runs the test suite and builds the image on every push; a
separate scheduled workflow retrains the model and versions it as an artifact.

## Architecture

```
Raw CSV
   |
   v
Preprocessing  (ColumnTransformer: impute + scale numeric, one-hot categorical)
   |
   v
Optuna study  -->  MLflow tracking  (params + metrics per trial)
   |
   v
Best model retrained on full training set  -->  evaluated on held-out test set
   |
   v
Saved pipeline (joblib)
   |
   v
FastAPI service  (Pydantic-validated /predict, /health)
   |
   v
Docker image
   |
   v
GitHub Actions  (CI: test + build  |  Scheduled: retrain + version)
```

## Results

Test-set performance of the tuned model (held-out 20%, evaluated once):

| Metric    | Value  |
|-----------|--------|
| AUC       | ~0.84  |
| Accuracy  | ~0.80  |
| Precision | ~0.65  |
| Recall    | ~0.55  |
| F1        | ~0.60  |

The model is tuned on AUC, which is threshold-independent. For a churn use case
where catching at-risk customers (recall) matters more than precision, the
decision threshold can be lowered below 0.5 to trade precision for recall
without retraining.

## Tech stack

- **Modeling:** XGBoost, scikit-learn
- **Tuning:** Optuna
- **Tracking:** MLflow
- **Serving:** FastAPI, Uvicorn, Pydantic
- **Packaging:** Docker
- **CI/CD:** GitHub Actions

## Project structure

```
customer-churn-mlops/
├── api/
│   ├── main.py            # FastAPI app: /predict and /health endpoints
│   └── schemas.py         # Pydantic request/response validation
├── src/
│   ├── preprocessing.py   # Data loading, cleaning, ColumnTransformer
│   └── train.py           # Optuna tuning + MLflow tracking + final training
├── tests/
│   └── test_api.py        # pytest suite for the API
├── models/
│   └── churn_model.joblib # Trained pipeline (preprocessor + model)
├── .github/workflows/
│   ├── ci.yml             # Test + Docker build on every push
│   └── retrain.yml        # Scheduled + manual retraining, versioned artifact
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup

Clone the repo and create a virtual environment:

```bash
git clone https://github.com/Harsha85018/customer-churn-mlops.git
cd customer-churn-mlops
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Dataset

This project uses the IBM Telco Customer Churn dataset (~7,000 customers). It is
not committed to the repo. Download it and place it at `data/telco_churn.csv`:

- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Usage

### Train the model

Run the Optuna study and train the final model (from the project root):

```bash
python src/train.py --n-trials 20
```

This tunes hyperparameters, logs every trial to MLflow, evaluates on the test
set, and saves the pipeline to `models/churn_model.joblib`.

### View experiment tracking

```bash
mlflow ui
```

Open http://127.0.0.1:5000 to browse runs, compare trials, and inspect metrics.

### Run the API locally

```bash
cd api
MODEL_PATH=../models/churn_model.joblib uvicorn main:app --reload --port 8000
```

Interactive docs are available at http://localhost:8000/docs.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,"PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85}'
```

Example response:

```json
{"churn_probability": 0.7118, "churn_prediction": "Yes", "risk_tier": "High"}
```

### Run with Docker

```bash
docker build -t churn-api .
docker run -d -p 8000:8000 --name churn-api churn-api
```

The container exposes the same endpoints and includes a health check.

### Run the tests

```bash
python -m pytest tests/ -v
```

## CI/CD

Two GitHub Actions workflows:

- **CI (`ci.yml`)** — runs on every push and pull request to `main`. Installs
  dependencies, runs the pytest suite, and builds the Docker image. The image
  build only runs if the tests pass.
- **Retrain (`retrain.yml`)** — runs on a weekly schedule and can be triggered
  manually. Downloads the dataset, retrains the model with the Optuna study, and
  uploads the resulting `churn_model.joblib` as a versioned build artifact.

## Possible extensions

- Push retrained models to a model registry or object storage (e.g. S3) instead
  of a build artifact.
- Add data-drift and performance monitoring to trigger retraining conditionally.
- Add threshold selection to the API to tune the precision/recall trade-off.
