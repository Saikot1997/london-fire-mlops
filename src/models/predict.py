import lightgbm as lgb
import xgboost as xgb
import pandas as pd
import json
import pickle
import numpy as np

START_YEAR = 2021
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[0]
processed_data_path = "data/processed/"
model_name = f"xgb_model_{''.join([char for char in TARGET if char.isupper()])}.pkl" # xgb_model.pkl 
            # f"lgbm_model_{''.join([char for char in TARGET if char.isupper()])}.txt"

def main(START_YEAR, TARGET, row_index=None):
    print(f"\nMaking predictions for target variable: {TARGET}")
    
    # Load test data based on target
    if TARGET == 'AttendanceTimeSeconds':
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_ATS.csv', index_col=False)
        model_path = f"models/{model_name}"
    elif TARGET == 'TravelTimeSeconds':
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_TTS.csv', index_col=False)
        model_path = f"models/{model_name}"
    else:
        raise ValueError("TARGET must be either 'AttendanceTimeSeconds' or 'TravelTimeSeconds'")
    
    # If no row_index provided, pick a random row
    if row_index is None:
        row_index = np.random.randint(0, len(X_test))
        print(f"No row specified, randomly selected row: {row_index}")
    
    # Validate row_index
    if row_index < 0 or row_index >= len(X_test):
        raise ValueError(f"row_index must be between 0 and {len(X_test)-1}")
    
    print(f"Predicting for row: {row_index}")
    
    # Get single row but keep as DataFrame
    X_single = X_test.iloc[row_index:row_index+1].copy()
    X_single.drop(columns=['DateOfCall_dt'], inplace=True, errors='ignore')
    
    # Load model and predict single row
    if model_name.endswith('.pkl'):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            prediction = model.predict(X_single)[0]  # Single prediction
            
    elif model_name.endswith('.txt'):   
        model = lgb.Booster(model_file=model_path)
        prediction = model.predict(X_single)[0]  # Single prediction
    
    print(f"Prediction for row {row_index}: {prediction:.2f} seconds ({prediction/60:.2f} minutes)")
    print(f"Input data:")
    for key, value in X_test.iloc[row_index].to_dict().items():
        print(f"  {key}: {value}")
    
    return {
        'row_index': row_index,
        'prediction': float(prediction),
        'prediction_minutes': round(float(prediction) / 60, 2),
        'input_data': X_test.iloc[row_index].to_dict()
    }

if __name__ == "__main__":
    # Now it will pick a random row by default:
    main(START_YEAR, TARGET)
    # Or you can still specify a specific row:
    # main(START_YEAR, TARGET, row_index=42)