"""
Preprocessing for the Telco Customer Churn dataset.

Loads and cleans the raw CSV, and builds a scikit-learn ColumnTransformer
that scales numeric features and one-hot encodes categorical ones. The same
transformer is reused at serving time so training and inference stay identical.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

TARGET_COL = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw Telco churn CSV and fix known data-quality issues."""
    df = pd.read_csv(path)

    # TotalCharges is stored as text with blanks for tenure-0 customers.
    # Coerce to numeric (blanks become NaN), then fill those with 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Convert the target from Yes/No text to 1/0.
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})

    return df


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer used for both training and inference."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return preprocessor


def get_train_test_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split into X_train, X_test, y_train, y_test, stratified on churn."""
    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


if __name__ == "__main__":
    df = load_raw_data("data/telco_churn.csv")
    print(f"Loaded {len(df)} rows")
    print(f"Churn rate: {df[TARGET_COL].mean():.2%}")
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")