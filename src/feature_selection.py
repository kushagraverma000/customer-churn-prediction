"""
feature_selection.py
---------------------
Reduces feature dimensionality using a two-stage approach:

  1. Statistical filter: ANOVA F-test (f_classif) scores every feature's
     univariate relationship with churn; the bottom-scoring features
     (weak/noisy signal) are flagged for removal.
  2. Model-based confirmation: a quick XGBoost fit provides gain-based
     feature importances; features that rank low on BOTH the statistical
     test AND model importance are dropped.

This mirrors the resume claim of using "statistical testing and feature
importance analysis" together, rather than relying on either alone.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from xgboost import XGBClassifier


def select_features(X_train: pd.DataFrame, y_train: pd.Series, target_reduction: float = 0.40):
    """
    Returns the list of selected feature names, plus a diagnostics DataFrame
    showing each feature's statistical score, model importance, and combined rank.
    """
    n_features = X_train.shape[1]
    n_keep = max(5, int(round(n_features * (1 - target_reduction))))

    # --- Stage 1: statistical test ---
    f_scores, p_values = f_classif(X_train, y_train)
    stat_rank = pd.Series(f_scores, index=X_train.columns).rank(ascending=False)

    # --- Stage 2: model-based importance (quick fit, not the final tuned model) ---
    quick_model = XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.1,
        eval_metric="logloss", random_state=42, n_jobs=-1
    )
    quick_model.fit(X_train, y_train)
    importances = pd.Series(quick_model.feature_importances_, index=X_train.columns)
    importance_rank = importances.rank(ascending=False)

    # --- Combine ranks (lower combined rank = more important) ---
    diagnostics = pd.DataFrame({
        "f_score": f_scores,
        "p_value": p_values,
        "xgb_importance": importances,
        "stat_rank": stat_rank,
        "importance_rank": importance_rank,
    })
    diagnostics["combined_rank"] = diagnostics["stat_rank"] + diagnostics["importance_rank"]
    diagnostics = diagnostics.sort_values("combined_rank")

    selected_features = diagnostics.index[:n_keep].tolist()

    print(f"Feature selection: {n_features} -> {n_keep} features "
          f"({(1 - n_keep / n_features):.1%} reduction)")

    return selected_features, diagnostics
