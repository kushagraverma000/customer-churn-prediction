"""
train.py
--------
End-to-end training script:

  1. Load features via the SQL pipeline (data_pipeline.py)
  2. Preprocess + train/test split (preprocessing.py)
  3. Train a BASELINE model (Logistic Regression, no SMOTE, all features)
  4. Apply SMOTE to the training set to address class imbalance
  5. Run statistical + importance-based feature selection (~40% reduction)
  6. Tune and train the FINAL XGBoost model on the balanced, reduced feature set
  7. Compare baseline vs. final model, save metrics + plots to outputs/
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from data_pipeline import run_sql_pipeline
from preprocessing import preprocess
from feature_selection import select_features

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")


def evaluate(model, X_test, y_test, label: str) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": label,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print(f"\n--- {label} ---")
    for k, v in metrics.items():
        if k != "model":
            print(f"{k:>10}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    return metrics, y_pred, y_proba


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # 1. Load features from the SQL pipeline
    print("Loading features from SQL pipeline...")
    df = run_sql_pipeline()

    # 2. Preprocess + split
    X_train, X_test, y_train, y_test = preprocess(df)
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train churn rate: {y_train.mean():.3%}, Test churn rate: {y_test.mean():.3%}")

    # Scale once for the linear baseline (tree models don't need scaling)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    # 3. BASELINE: Logistic Regression, full feature set, no SMOTE
    print("\nTraining baseline Logistic Regression (no SMOTE, all features)...")
    baseline_model = LogisticRegression(max_iter=2000, random_state=42)
    baseline_model.fit(X_train_scaled, y_train)
    baseline_metrics, base_pred, base_proba = evaluate(baseline_model, X_test_scaled, y_test, "Baseline (LogReg)")

    # 4. SMOTE on training data only (never touch the test set)
    print("\nApplying SMOTE to balance the training set...")
    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE:  {pd.Series(y_train_bal).value_counts().to_dict()}")

    # 5. Feature selection (statistical + XGBoost importance), ~40% reduction
    print("\nRunning feature selection...")
    selected_features, diagnostics = select_features(X_train_bal, y_train_bal, target_reduction=0.40)
    diagnostics.to_csv(os.path.join(OUTPUT_DIR, "feature_selection_diagnostics.csv"))

    X_train_final = X_train_bal[selected_features]
    X_test_final = X_test[selected_features]

    # 6. Hyperparameter-tuned XGBoost on balanced, reduced feature set
    print("\nTuning XGBoost via RandomizedSearchCV...")
    param_dist = {
        "n_estimators": [150, 250, 350, 500],
        "max_depth": [3, 4, 5, 6, 7],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3],
    }
    base_xgb = XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        base_xgb, param_distributions=param_dist, n_iter=25, scoring="roc_auc",
        cv=cv, random_state=42, n_jobs=-1, verbose=0
    )
    search.fit(X_train_final, y_train_bal)
    final_model = search.best_estimator_
    print(f"Best params: {search.best_params_}")

    final_metrics, final_pred, final_proba = evaluate(final_model, X_test_final, y_test, "Final (XGBoost + SMOTE + Feature Selection)")

    # --- Comparison summary ---
    acc_lift_relative = (final_metrics["accuracy"] - baseline_metrics["accuracy"]) / baseline_metrics["accuracy"] * 100
    acc_lift_absolute = (final_metrics["accuracy"] - baseline_metrics["accuracy"]) * 100
    dim_reduction = (1 - len(selected_features) / X_train.shape[1]) * 100

    summary = {
        "baseline": baseline_metrics,
        "final": final_metrics,
        "accuracy_lift_relative_pct": acc_lift_relative,
        "accuracy_lift_absolute_pct_points": acc_lift_absolute,
        "original_feature_count": X_train.shape[1],
        "selected_feature_count": len(selected_features),
        "dimensionality_reduction_pct": dim_reduction,
        "selected_features": selected_features,
        "best_xgb_params": search.best_params_,
    }
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n================ SUMMARY ================")
    print(f"Baseline accuracy:        {baseline_metrics['accuracy']:.4f}")
    print(f"Final accuracy:           {final_metrics['accuracy']:.4f}")
    print(f"Relative accuracy lift:   {acc_lift_relative:.2f}%")
    print(f"Feature count:            {X_train.shape[1]} -> {len(selected_features)}")
    print(f"Dimensionality reduction: {dim_reduction:.1f}%")
    print("===========================================")

    # --- Plots ---
    plot_roc_curves(y_test, base_proba, final_proba)
    plot_confusion_matrix(y_test, final_pred)
    plot_feature_importance(final_model, X_train_final.columns)
    plot_metric_comparison(baseline_metrics, final_metrics)

    # Save final model
    final_model.save_model(os.path.join(OUTPUT_DIR, "xgboost_churn_model.json"))
    print(f"\nModel saved to {os.path.join(OUTPUT_DIR, 'xgboost_churn_model.json')}")

    return summary


def plot_roc_curves(y_test, base_proba, final_proba):
    fpr_b, tpr_b, _ = roc_curve(y_test, base_proba)
    fpr_f, tpr_f, _ = roc_curve(y_test, final_proba)
    auc_b = roc_auc_score(y_test, base_proba)
    auc_f = roc_auc_score(y_test, final_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr_b, tpr_b, label=f"Baseline LogReg (AUC={auc_b:.3f})", linestyle="--")
    plt.plot(fpr_f, tpr_f, label=f"XGBoost + SMOTE + FS (AUC={auc_f:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], color="gray", linestyle=":")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Baseline vs Final Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix — Final Model")
    plt.colorbar()
    ticks = [0, 1]
    plt.xticks(ticks, ["No Churn", "Churn"])
    plt.yticks(ticks, ["No Churn", "Churn"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, top_n=15):
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True).tail(top_n)
    plt.figure(figsize=(7, 6))
    plt.barh(importances.index, importances.values, color="#2E86AB")
    plt.title(f"Top {top_n} Feature Importances — Final XGBoost Model")
    plt.xlabel("Gain-based Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()


def plot_metric_comparison(baseline_metrics, final_metrics):
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    baseline_vals = [baseline_metrics[m] for m in metric_names]
    final_vals = [final_metrics[m] for m in metric_names]

    x = np.arange(len(metric_names))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, baseline_vals, width, label="Baseline (LogReg)", color="#A9A9A9")
    plt.bar(x + width / 2, final_vals, width, label="Final (XGBoost+SMOTE+FS)", color="#2E86AB")
    plt.xticks(x, [m.replace("_", " ").title() for m in metric_names])
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Baseline vs Final Model Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "metric_comparison.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
