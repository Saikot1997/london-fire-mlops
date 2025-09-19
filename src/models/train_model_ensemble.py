import pandas as pd
import numpy as np
import pickle
import os
from statsmodels.tsa.statespace.sarimax import SARIMAX
from train_model_xgb import train_xgb
from mlflow_helpers import log_and_register_ensemble_model

from src.misc.helper_functions import prepare_time_series_data, train_sarimax_model

processed_data_path = "data/processed/"

def train_ensemble_single_target(start_year, target, xgb_weight=0.6, sarimax_top_n=10):
    """
    Train an XGB + SARIMAX ensemble for a single target.
    Uses only top XGB features for SARIMAX to reduce memory usage.
    Returns XGB model, SARIMAX model, and ensemble metrics.
    """
    suffix = "ATS" if target == "AttendanceTimeSeconds" else "TTS"

    # -----------------------------
    # Load training data
    # -----------------------------
    X_train_full = pd.read_csv(f"{processed_data_path}X_train_{start_year}_{suffix}.csv")
    y_train = pd.read_csv(f"{processed_data_path}y_train_{start_year}_{suffix}.csv")
    X_test_full = pd.read_csv(f"{processed_data_path}X_test_{start_year}_{suffix}.csv")
    y_test = pd.read_csv(f"{processed_data_path}y_test_{start_year}_{suffix}.csv")

    # -----------------------------
    # Prepare XGB data (drop date column)
    # -----------------------------
    X_train_xgb = X_train_full.drop(columns=['DateOfCall_dt'], errors='ignore')
    X_test_xgb = X_test_full.drop(columns=['DateOfCall_dt'], errors='ignore')

    # -----------------------------
    # Train XGB
    # -----------------------------
    xgb_model, metrics_xgb = train_xgb(start_year, target)

    # -----------------------------
    # Prepare SARIMAX data (keep date column)
    # -----------------------------
    X_train_ts, y_train_ts = prepare_time_series_data(X_train_full, y_train)
    X_test_ts, y_test_ts = prepare_time_series_data(X_test_full, y_test)

    # -----------------------------
    # Reduce SARIMAX features to top N XGB features
    # -----------------------------
    importance_df = pd.read_csv(f"models/feature_importance_{target}.csv")
    top_features = importance_df['feature'].head(sarimax_top_n).tolist()

    X_train_ts_reduced = X_train_ts[top_features]
    X_test_ts_reduced = X_test_ts[top_features]

    # -----------------------------
    # Train SARIMAX on reduced features
    # -----------------------------
    sarimax_model, sarimax_features = train_sarimax_model(X_train_ts_reduced, y_train_ts)

    # -----------------------------
    # Log ensemble model and metrics
    # -----------------------------
    ensemble_metrics = log_and_register_ensemble_model(
        xgb_model=xgb_model,
        sarimax_model=sarimax_model,
        sarimax_features=sarimax_features,
        X_test=X_test_full,  # Keep full X_test for ensemble predictions
        y_test=y_test,
        TARGET=target,
        xgb_weight=xgb_weight
    )

    # -----------------------------
    # Save models locally
    # -----------------------------
    os.makedirs("models/ensemble", exist_ok=True)
    with open(f"models/ensemble/xgb_model_{''.join([c for c in target if c.isupper()])}.pkl", "wb") as f:
        pickle.dump(xgb_model, f)
    with open(f"models/ensemble/sarimax_model_{''.join([c for c in target if c.isupper()])}.pkl", "wb") as f:
        pickle.dump(sarimax_model, f)

    print(f"\n✅ Ensemble training complete for target: {target}\n")
    return xgb_model, sarimax_model, metrics_xgb, ensemble_metrics


if __name__ == "__main__":
    # Example usage
    START_YEAR = 2023
    TARGET = 'AttendanceTimeSeconds'  # or 'TravelTimeSeconds'
    train_ensemble_single_target(START_YEAR, TARGET)
