import os
import sys
import numpy as np
import pandas as pd
import json
import pickle
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow_helpers import EnsembleModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.misc.helper_functions import prepare_time_series_data

XGB_WEIGHT = 0.6  # Weight for XGBoost in the ensemble
START_YEAR = 2021
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[0]
processed_data_path = "data/processed/"

sar_model_name = f"SARIMAX_model_e1_{''.join([char for char in TARGET if char.isupper()])}.pkl" # xgb_model.pkl lgbm_model.txt
xgb_model_name = f"xgb_model_e2_{''.join([char for char in TARGET if char.isupper()])}.pkl" # xgb_model.pkl lgbm_model.txt



def main(START_YEAR, TARGET, row_index=None):
    print(f"\nMaking predictions for target variable: {TARGET}")
    
    # Load test data based on target
    if TARGET == 'AttendanceTimeSeconds':
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_ATS.csv', index_col=False)
        y_test = pd.read_csv(processed_data_path + f'y_test_{START_YEAR}_ATS.csv', index_col=False)
        X_test_ts, y_test_ts = prepare_time_series_data(X_test, y_test)
        model_path1 = f"models/{sar_model_name}"
        model_path2 = f"models/{xgb_model_name}"
    elif TARGET == 'TravelTimeSeconds':
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_TTS.csv', index_col=False)
        y_test = pd.read_csv(processed_data_path + f'y_test_{START_YEAR}_TTS.csv', index_col=False)
        X_test_ts, y_test_ts = prepare_time_series_data(X_test, y_test)
        model_path1 = f"models/{sar_model_name}"
        model_path2 = f"models/{xgb_model_name}"
    else:
        raise ValueError("TARGET must be either 'AttendanceTimeSeconds' or 'TravelTimeSeconds'")
    
    # If no row_index provided, pick a random row
    if row_index is None:
        row_index = np.random.randint(0, len(X_test))
        print(f"No row specified, randomly selected row: {row_index}")

    if row_index < 0 or row_index >= len(X_test):
        raise ValueError(f"row_index must be between 0 and {len(X_test)-1}")

    # Get single row data
    X_single = X_test.iloc[row_index:row_index+1].copy()
    X_single.drop(columns=['DateOfCall_dt'], inplace=True, errors='ignore')
    actual_value = y_test.iloc[row_index, 0]  

    # SARIMAX prediction
    with open(model_path1, 'rb') as f:
        sarimax_model, sarimax_features = pickle.load(f)
        sarimax_pred = sarimax_model.forecast(steps=1, exog=X_single[sarimax_features])
        sarimax_pred = sarimax_pred.iloc[0]  # Use .iloc[0] for pandas Series
    # XGBoost prediction  
    with open(model_path2, 'rb') as f:
        xgb_model = pickle.load(f)
        xgb_pred = xgb_model.predict(X_single)[0]  # This one is correct - numpy array

    # Ensemble prediction
    ensemble = EnsembleModel(xgb_model, sarimax_model, sarimax_features, xgb_weight=XGB_WEIGHT)
    ensemble_pred = ensemble.predict(None, X_single)
    if isinstance(ensemble_pred, np.ndarray):
        ensemble_pred = ensemble_pred[0]  # Extract scalar from array

    print(f"\nPredictions for row {row_index}:")
    print(f"Actual value: {actual_value:.2f} seconds ({actual_value/60:.2f} minutes)")
    print(f"SARIMAX prediction: {sarimax_pred:.2f} seconds ({sarimax_pred/60:.2f} minutes)")
    print(f"XGBoost prediction: {xgb_pred:.2f} seconds ({xgb_pred/60:.2f} minutes)")
    print(f"Ensemble prediction: {ensemble_pred:.2f} seconds ({ensemble_pred/60:.2f} minutes)")
    
    # Calculate individual prediction errors
    sarimax_error = abs(actual_value - sarimax_pred)
    xgb_error = abs(actual_value - xgb_pred)
    ensemble_error = abs(actual_value - ensemble_pred)
    
    print(f"\nAbsolute errors:")
    print(f"SARIMAX error: {sarimax_error:.2f} seconds")
    print(f"XGBoost error: {xgb_error:.2f} seconds")
    print(f"Ensemble error: {ensemble_error:.2f} seconds")
    
    return {
        'row_index': row_index,
        'actual_value': float(actual_value),
        'predictions': {
            'sarimax': float(sarimax_pred),
            'xgboost': float(xgb_pred),
            'ensemble': float(ensemble_pred)
        },
        'errors': {
            'sarimax': float(sarimax_error),
            'xgboost': float(xgb_error),
            'ensemble': float(ensemble_error)
        },
        'input_data': X_test.iloc[row_index].to_dict()
    }

if __name__ == "__main__":
    main(START_YEAR, TARGET)