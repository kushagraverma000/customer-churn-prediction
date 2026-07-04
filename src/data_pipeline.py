"""
data_pipeline.py
----------------
Executes the SQL feature-engineering pipeline (sql/feature_pipeline.sql)
against the SQLite warehouse and returns the model-ready feature table
as a pandas DataFrame. In production this same query would run against
a proper SQL warehouse (Snowflake/BigQuery/Redshift); SQLite stands in
here so the whole project is runnable end-to-end with no external infra.
"""

import sqlite3
import pandas as pd
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "churn.db")
SQL_PATH = os.path.join(os.path.dirname(__file__), "..", "sql", "feature_pipeline.sql")


def run_sql_pipeline(db_path: str = DB_PATH, sql_path: str = SQL_PATH) -> pd.DataFrame:
    with open(sql_path, "r") as f:
        sql_script = f.read()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(sql_script)
        df = pd.read_sql("SELECT * FROM customer_features", conn)
    finally:
        conn.close()
    return df


if __name__ == "__main__":
    features = run_sql_pipeline()
    print(features.shape)
    print(features.head())
    print("\nChurn rate:", features["churn"].mean())
    print("\nMissing values per column:\n", features.isna().sum()[features.isna().sum() > 0])
