import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import os
import sys


import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.misc.helper_functions import prepare_time_series_data, train_sarimax_model

START_YEAR = 2021
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[1]
processed_data_path = "data/processed/"

def main(START_YEAR, TARGET):
    print(f"\nTraining model for target variable: {TARGET}")
    if TARGET == 'AttendanceTimeSeconds':
        X_train = pd.read_csv(processed_data_path + f'X_train_{START_YEAR}_ATS.csv', index_col=False)
        y_train = pd.read_csv(processed_data_path + f'y_train_{START_YEAR}_ATS.csv', index_col=False)
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_ATS.csv', index_col=False)
        y_test = pd.read_csv(processed_data_path + f'y_test_{START_YEAR}_ATS.csv', index_col=False)
    elif TARGET == 'TravelTimeSeconds':
        X_train = pd.read_csv(processed_data_path + f'X_train_{START_YEAR}_TTS.csv', index_col=False)
        y_train = pd.read_csv(processed_data_path + f'y_train_{START_YEAR}_TTS.csv', index_col=False)
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_TTS.csv', index_col=False)
        y_test = pd.read_csv(processed_data_path + f'y_test_{START_YEAR}_TTS.csv', index_col=False)
    else:
        raise ValueError("TARGET must be either 'AttendanceTimeSeconds' or 'TravelTimeSeconds'")
    
    ## get the sarimax input
    X_train_ts, y_train_ts = prepare_time_series_data(X_train, y_train)
    X_test_ts, y_test_ts = prepare_time_series_data(X_test, y_test)

    # Train SARIMAX model
    sarimax_model, sarimax_features = train_sarimax_model(X_train_ts, y_train_ts)
    X_exog_test = X_test_ts[sarimax_features]
    # Make predictions
    sarimax_preds = sarimax_model.forecast(steps=len(X_test_ts), exog=X_exog_test)

    # Evaluate SARIMAX model
    sarimax_mae = mean_absolute_error(y_test_ts, sarimax_preds)
    sarimax_rmse = np.sqrt(mean_squared_error(y_test_ts, sarimax_preds))
    sarimax_r2 = r2_score(y_test_ts, sarimax_preds)

    print(f"SARIMAX Model Evaluation Metrics:")
    print(f"MAE: {sarimax_mae}")
    print(f"RMSE: {sarimax_rmse}")
    print(f"R2: {sarimax_r2}")

    # Save model
    import os
    os.makedirs("models", exist_ok=True)
    model_path = f"models/sarimax_model_e1_{''.join([char for char in TARGET if char.isupper()])}.pkl"

    with open(model_path, 'wb') as f:
        pickle.dump([sarimax_model, sarimax_features], f)

    print(f"\nSARIMAX ensemble model saved to {model_path}")


    # Convert DataFrames to Series for xgb target variables
    y_train = y_train.iloc[:, 0]
    y_test = y_test.iloc[:, 0]

    # XGBoost parameters
    params = {
        'objective': 'reg:squarederror',
        'max_depth': 5,                  # Equivalent to controlling complexity (default: 6)
        'learning_rate': 0.1,            # (default: 0.3)
        'subsample': 0.8,                # = bagging_fraction
        'colsample_bytree': 0.8,         # = feature_fraction
        'reg_alpha': 0.2,                # L1 regularization (lambda_l1)
        'reg_lambda': 0.2,               # L2 regularization (lambda_l2)
        'min_child_weight': 200,         # Similar to min_data_in_leaf
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 1
    }
    # Create XGBoost model
    model = xgb.XGBRegressor(
        n_estimators=3000,
        early_stopping_rounds=100,
        eval_metric='rmse',
        **params
    )
    X_train = X_train.drop(columns=['DateOfCall_dt'])
    X_test = X_test.drop(columns=['DateOfCall_dt'])
    # Train model with validation
    print("\nTraining XGBoost model...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=100
    )

    # Evaluate model
    xgb_preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, xgb_preds)
    rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
    r2 = r2_score(y_test, xgb_preds)

    print(f"\nEvaluation metrics:")
    print(f"MAE: {mae}")
    print(f"RMSE: {rmse}")
    print(f"R2: {r2}")

    # Feature importance
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 10 features:")
    print(importance.head(10))

    # Save model
    import os
    os.makedirs("models", exist_ok=True)
    model_path = f"models/xgb_model_e2_{''.join([char for char in TARGET if char.isupper()])}.pkl"

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\nXGB ensemble model saved to {model_path}")

    XGB_WEIGHT = 0.6
    SARIMAX_WEIGHT = 1 - XGB_WEIGHT

    ensemble_preds = (XGB_WEIGHT * xgb_preds) + (SARIMAX_WEIGHT * sarimax_preds)

    # Evaluate ensemble model
    ensemble_mae = mean_absolute_error(y_test, ensemble_preds)
    ensemble_rmse = np.sqrt(mean_squared_error(y_test, ensemble_preds))
    ensemble_r2 = r2_score(y_test, ensemble_preds)

    print(f"\nEnsemble Model Evaluation Metrics for {''.join([char for char in TARGET if char.isupper()])}:")
    print(f"MAE: {ensemble_mae}")
    print(f"RMSE: {ensemble_rmse}")
    print(f"R2: {ensemble_r2}")
    return ensemble_mae, ensemble_rmse, ensemble_r2

if __name__ == "__main__":
    main(START_YEAR, TARGET)