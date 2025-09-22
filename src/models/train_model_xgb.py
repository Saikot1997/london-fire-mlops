import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error
import pickle
import os

from mlflow_helpers import log_and_register_xgb_model

processed_data_path = "data/processed/"

def train_xgb(START_YEAR, TARGET, n_estimators=2000):
    print(f"\nTraining XGBoost for {TARGET}")

    # -----------------------------
    # Load Data
    # -----------------------------
    suffix = "ATS" if TARGET == "AttendanceTimeSeconds" else "TTS"
    X_train = pd.read_csv(f"{processed_data_path}X_train_{START_YEAR}_{suffix}.csv")
    y_train = pd.read_csv(f"{processed_data_path}y_train_{START_YEAR}_{suffix}.csv").iloc[:, 0]
    X_test = pd.read_csv(f"{processed_data_path}X_test_{START_YEAR}_{suffix}.csv")
    y_test = pd.read_csv(f"{processed_data_path}y_test_{START_YEAR}_{suffix}.csv").iloc[:, 0]

    X_train = X_train.drop(columns=['DateOfCall_dt'], errors='ignore')
    X_test = X_test.drop(columns=['DateOfCall_dt'], errors='ignore')

    # -----------------------------
    # XGBoost parameters (converted from LightGBM)
    # -----------------------------
    params = {
        'objective': 'reg:squarederror',
        'max_depth': 5,                  # Equivalent to controlling complexity (default: 6)
        'learning_rate': 0.1,            # Same as LightGBM (default: 0.3)
        'subsample': 0.8,                # Same as bagging_fraction
        'colsample_bytree': 0.8,         # Same as feature_fraction
        'reg_alpha': 0.2,                # L1 regularization (lambda_l1)
        'reg_lambda': 0.2,               # L2 regularization (lambda_l2)
        'min_child_weight': 200,         # Similar to min_data_in_leaf
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 1
    }

    # -----------------------------
    # Parameter grid (for later use)
    # -----------------------------
    """
    param_grid = {
        'max_depth': [4, 5, 6],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'reg_alpha': [0.0, 0.1, 0.2],
        'reg_lambda': [0.1, 0.2, 0.5],
        'min_child_weight': [100, 200, 300]
    }
    """

    # -----------------------------
    # Train XGBoost
    # -----------------------------
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        eval_metric='rmse',
        **params
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=True  # You can set to False to suppress output
    )

    # Predict & RMSE
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"RMSE for {TARGET}: {rmse:.4f}")

    # -----------------------------
    # Feature importance
    # -----------------------------
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    # -----------------------------
    # Save locally
    # -----------------------------
    os.makedirs("models", exist_ok=True)
    model_path = f"models/xgb_model_{''.join([c for c in TARGET if c.isupper()])}.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    importance.to_csv(f"models/feature_importance_{TARGET}.csv", index=False)

    # -----------------------------
    # Log & register via mlops.py
    # -----------------------------
    metrics = log_and_register_xgb_model(model, X_test, y_test, TARGET, importance)

    return model, metrics


if __name__ == "__main__":
    # Example usage
    START_YEAR = 2023
    TARGET = 'AttendanceTimeSeconds'  # or 'TravelTimeSeconds'
    train_xgb(START_YEAR, TARGET)
