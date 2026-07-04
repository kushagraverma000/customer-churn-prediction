"""
preprocessing.py
----------------
Cleans and encodes the raw feature table into a numeric matrix ready
for modeling: missing-value imputation, one-hot encoding of categoricals,
and a stratified train/test split.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

CATEGORICAL_COLS = ["contract_type", "internet_service", "payment_method", "account_region_code"]
DROP_COLS = ["customer_id"]
TARGET = "churn"


def preprocess(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    df = df.copy()

    # Impute the handful of NaNs created by tenure_months == 0 (new customers)
    df["billed_per_tenure_month"] = df["billed_per_tenure_month"].fillna(
        df["billed_per_tenure_month"].median()
    )
    # app_rating_given has genuine missingness (customers who never rated the app)
    df["app_rating_given"] = df["app_rating_given"].fillna(-1)

    df = df.drop(columns=DROP_COLS)
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)

    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test
