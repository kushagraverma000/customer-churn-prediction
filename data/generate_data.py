"""
generate_data.py
----------------
Simulates a realistic telecom/subscription customer base with two raw source
tables (as if pulled from separate OLTP systems, which is why we later need a
SQL join/aggregation pipeline to build a model-ready feature table):

  1. customers_raw        -> demographic + account/behavioral attributes
  2. transactions_raw     -> monthly transactional history (billing, usage, support)

Churn is injected via a latent propensity function so the dataset has real,
learnable signal (mirroring how tenure, support friction, usage decline and
pricing sensitivity drive churn in practice) rather than being pure noise.

Output: data/churn.db (SQLite) with both raw tables loaded.
"""

import numpy as np
import pandas as pd
import sqlite3
import os

RNG_SEED = 42
N_CUSTOMERS = 20000
N_MONTHS_HISTORY = 6  # months of transactional history per customer

np.random.seed(RNG_SEED)


def generate_customers(n=N_CUSTOMERS) -> pd.DataFrame:
    customer_id = np.arange(100000, 100000 + n)

    tenure_months = np.random.gamma(shape=2.0, scale=14, size=n).astype(int).clip(0, 72)
    contract_type = np.random.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20]
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.45, 0.20]
    )
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n, p=[0.35, 0.20, 0.22, 0.23],
    )
    monthly_charges = np.round(np.random.normal(70, 25, size=n).clip(18, 150), 2)
    senior_citizen = np.random.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = np.random.choice([0, 1], size=n, p=[0.52, 0.48])
    dependents = np.random.choice([0, 1], size=n, p=[0.70, 0.30])
    paperless_billing = np.random.choice([0, 1], size=n, p=[0.41, 0.59])

    tech_support = np.random.choice([0, 1], size=n, p=[0.60, 0.40])
    online_security = np.random.choice([0, 1], size=n, p=[0.65, 0.35])
    streaming_tv = np.random.choice([0, 1], size=n, p=[0.55, 0.45])
    streaming_movies = np.random.choice([0, 1], size=n, p=[0.55, 0.45])
    multiple_lines = np.random.choice([0, 1], size=n, p=[0.58, 0.42])

    # Weak / noise-heavy columns included on purpose: in real feature stores,
    # not every column pulled into a wide feature table carries real signal.
    # These give the feature-selection stage genuine (not staged) work to do.
    loyalty_survey_score = np.random.normal(5, 2, size=n).clip(0, 10)
    app_rating_given = np.random.choice([0, 1, 2, 3, 4, 5, np.nan], size=n,
                                         p=[0.1, 0.03, 0.05, 0.1, 0.15, 0.27, 0.30])
    referral_count = np.random.poisson(0.3, size=n)
    account_region_code = np.random.choice(["R1", "R2", "R3", "R4", "R5"], size=n)
    marketing_opt_in = np.random.choice([0, 1], size=n, p=[0.55, 0.45])

    df = pd.DataFrame({
        "customer_id": customer_id,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "internet_service": internet_service,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "paperless_billing": paperless_billing,
        "tech_support": tech_support,
        "online_security": online_security,
        "streaming_tv": streaming_tv,
        "streaming_movies": streaming_movies,
        "multiple_lines": multiple_lines,
        "loyalty_survey_score": np.round(loyalty_survey_score, 1),
        "app_rating_given": app_rating_given,
        "referral_count": referral_count,
        "account_region_code": account_region_code,
        "marketing_opt_in": marketing_opt_in,
    })
    return df


def generate_transactions(customers: pd.DataFrame, n_months=N_MONTHS_HISTORY) -> pd.DataFrame:
    """Simulate monthly billing + usage + support-interaction logs per customer."""
    records = []
    for _, row in customers.iterrows():
        cid = row["customer_id"]
        base_usage = np.random.normal(300, 80)  # base minutes/GB usage proxy
        usage_trend = np.random.normal(0, 1)     # declining usage often precedes churn

        for m in range(n_months):
            usage = max(0, base_usage + usage_trend * m * 8 + np.random.normal(0, 20))
            late_payment = np.random.choice([0, 1], p=[0.88, 0.12])
            support_calls = np.random.poisson(0.35 + (0.4 if row["tech_support"] == 0 else 0))
            data_overage_charge = round(max(0, np.random.normal(3, 6)), 2)
            amount_billed = round(row["monthly_charges"] + data_overage_charge, 2)

            records.append({
                "customer_id": cid,
                "month_index": m,
                "usage_units": round(usage, 2),
                "support_calls": support_calls,
                "late_payment_flag": late_payment,
                "data_overage_charge": data_overage_charge,
                "amount_billed": amount_billed,
            })
    return pd.DataFrame.from_records(records)


def inject_churn_label(customers: pd.DataFrame, tx_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Latent-propensity churn label with deliberate NON-LINEAR structure:
    interaction effects, a threshold effect, and a non-monotonic tenure
    ("second-year itch") effect. A plain linear model can only capture the
    additive/main-effect terms below; the interaction and threshold terms
    are the kind of signal a tree ensemble (XGBoost) picks up but a
    logistic-regression baseline structurally cannot -- which is the whole
    point of comparing the two.
    """
    df = customers.merge(tx_summary, on="customer_id", how="left")

    month_to_month = (df["contract_type"] == "Month-to-month").astype(int)
    electronic_check = (df["payment_method"] == "Electronic check").astype(int)
    high_charges = (df["monthly_charges"] > 90).astype(int)
    low_tenure = (df["tenure_months"] < 6).astype(int)
    second_year_itch = ((df["tenure_months"] >= 10) & (df["tenure_months"] <= 18)).astype(int)

    z = (
        # --- linear / main effects (a logistic regression CAN learn these) ---
        -0.022 * df["tenure_months"]
        + 0.35 * month_to_month
        + 0.22 * electronic_check
        - 0.22 * df["tech_support"]
        - 0.15 * df["online_security"]
        + 0.20 * df["avg_support_calls"]
        + 0.35 * df["late_payment_rate"]
        - 0.008 * df["usage_trend_slope"]
        + 0.15 * df["senior_citizen"]
        - 0.10 * df["partner"]

        # --- non-linear structure (rewards a tree ensemble like XGBoost) ---
        + 1.90 * (month_to_month * high_charges)               # price sensitivity ONLY for M2M+expensive plans
        + 1.35 * (low_tenure * (df["avg_support_calls"] > 1))   # early-life friction spike
        + 1.20 * second_year_itch                               # non-monotonic tenure effect
        + 1.05 * ((df["late_payment_rate"] > 0.2) & (df["tech_support"] == 0)).astype(int)  # compounding risk
        - 0.90 * (df["referral_count"] >= 2).astype(int)        # loyal-referrer protective threshold
        + 0.65 * (high_charges & (df["online_security"] == 0) & (df["internet_service"] == "Fiber optic")).astype(int)  # fiber premium risk

        + np.random.normal(0, 0.55, size=len(df))  # irreducible noise
    )
    prob = 1 / (1 + np.exp(-z))
    df["churn"] = (prob > np.percentile(prob, 73)).astype(int)  # ~27% churn base rate
    return df


def build_and_save():
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    customers = generate_customers()
    tx = generate_transactions(customers)

    # Pre-aggregate a couple of raw signals needed only to make churn labels
    # realistic (the REAL feature engineering happens later, in SQL).
    tx_summary = tx.groupby("customer_id").agg(
        avg_support_calls=("support_calls", "mean"),
        late_payment_rate=("late_payment_flag", "mean"),
    ).reset_index()
    trend = tx.groupby("customer_id").apply(
        lambda g: np.polyfit(g["month_index"], g["usage_units"], 1)[0]
    ).reset_index(name="usage_trend_slope")
    tx_summary = tx_summary.merge(trend, on="customer_id")

    customers_labeled = inject_churn_label(customers, tx_summary)
    customers_labeled = customers_labeled.drop(
        columns=["avg_support_calls", "late_payment_rate", "usage_trend_slope"]
    )

    db_path = os.path.join(os.path.dirname(__file__), "churn.db")
    conn = sqlite3.connect(db_path)
    customers_labeled.to_sql("customers_raw", conn, if_exists="replace", index=False)
    tx.to_sql("transactions_raw", conn, if_exists="replace", index=False)
    conn.close()

    print(f"Saved {len(customers_labeled)} customers and {len(tx)} transaction rows to {db_path}")
    print(f"Churn rate: {customers_labeled['churn'].mean():.3%}")


if __name__ == "__main__":
    build_and_save()
