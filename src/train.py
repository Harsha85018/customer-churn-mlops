"""
Training pipeline for churn prediction.

Runs an Optuna study to tune XGBoost, logging every trial to MLflow, then
retrains the best configuration on the full training set and evaluates once
on the held-out test set. Saves the final pipeline (preprocessor + model)
for the API to serve.
"""

import argparse
import os
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joblib
import mlflow
import mlflow.sklearn
import optuna
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
)
from sklearn.pipeline import Pipeline

from preprocessing import load_raw_data, build_preprocessor, get_train_test_split

MLFLOW_EXPERIMENT_NAME = "churn-prediction"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.joblib")


def objective(trial, X_train, y_train, X_valid, y_valid, preprocessor):
    """One Optuna trial: sample hyperparameters, train, score AUC on validation."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }

    model = xgb.XGBClassifier(**params, eval_metric="auc", random_state=42)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)

    preds_proba = pipeline.predict_proba(X_valid)[:, 1]
    auc = roc_auc_score(y_valid, preds_proba)

    # Log this trial as a nested run under the parent study run.
    with mlflow.start_run(nested=True):
        mlflow.log_params(params)
        mlflow.log_metric("val_auc", auc)

    return auc


def train_final_model(best_params, X_train, y_train, X_test, y_test, preprocessor):
    """Retrain on the full training set with the best params, score once on test."""
    model = xgb.XGBClassifier(**best_params, eval_metric="auc", random_state=42)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    preds_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "test_auc": roc_auc_score(y_test, preds_proba),
        "test_f1": f1_score(y_test, preds),
        "test_precision": precision_score(y_test, preds),
        "test_recall": recall_score(y_test, preds),
        "test_accuracy": accuracy_score(y_test, preds),
    }
    return pipeline, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/telco_churn.csv")
    parser.add_argument("--n-trials", type=int, default=30)
    args = parser.parse_args()

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    df = load_raw_data(args.data_path)
    X_train_full, X_test, y_train_full, y_test = get_train_test_split(df)

    # Carve a validation split out of the training data for Optuna to tune
    # against, keeping the test set sealed until the final evaluation.
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.2,
        random_state=42, stratify=y_train_full
    )

    preprocessor = build_preprocessor()

    print(f"Starting Optuna study with {args.n_trials} trials...")
    with mlflow.start_run(run_name="optuna-parent-run"):
        study = optuna.create_study(direction="maximize", study_name="xgb-churn")
        study.optimize(
            lambda t: objective(t, X_train, y_train, X_valid, y_valid, preprocessor),
            n_trials=args.n_trials,
        )

        print(f"\nBest validation AUC: {study.best_value:.4f}")
        print(f"Best params: {study.best_params}")

        mlflow.log_metric("best_val_auc", study.best_value)

        print("\nRetraining final model on full training set...")
        final_pipeline, test_metrics = train_final_model(
            study.best_params, X_train_full, y_train_full, X_test, y_test, preprocessor
        )

        for name, value in test_metrics.items():
            mlflow.log_metric(name, value)
            print(f"  {name}: {value:.4f}")

        mlflow.sklearn.log_model(final_pipeline, "model")

        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(final_pipeline, MODEL_PATH)
        print(f"\nSaved final pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()