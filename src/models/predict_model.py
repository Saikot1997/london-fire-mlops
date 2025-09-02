import lightgbm as lgb
import xgboost as xgb
import pandas as pd
import json
import pickle

START_YEAR = 2021
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[0]
processed_data_path = "data/processed/"
model_name = "xgb_model.pkl" # xgb_model.pkl lgbm_model.txt

def main(START_YEAR, TARGET):
    print(f"\nMaking predictions for target variable: {TARGET}")
    
    # Load test data based on target
    if TARGET == 'AttendanceTimeSeconds':
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_ATS.csv', index_col=False)
        X_test.drop(columns=['DateOfCall_dt'], inplace=True, errors='ignore')
        model_path = f"models/{model_name}"
    elif TARGET == 'TravelTimeSeconds':
        X_test = pd.read_csv(processed_data_path + f'X_test_{START_YEAR}_TTS.csv', index_col=False)
        X_test.drop(columns=['DateOfCall_dt'], inplace=True, errors='ignore')
        model_path = f"models/{model_name}"
    else:
        raise ValueError("TARGET must be either 'AttendanceTimeSeconds' or 'TravelTimeSeconds'")
    
    # Load model
    if model_name.endswith('.pkl'):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            predictions = model.predict(X_test)
            importance = model.feature_importances_
            feature_names = X_test.columns.tolist()
            feature_importance = {feature_names[i]: float(importance[i]) for i in range(len(feature_names))}


    elif model_name.endswith('.txt'):   
        model = lgb.Booster(model_file=model_path)
        predictions = model.predict(X_test)
        importance = model.feature_importance(importance_type='gain')
        feature_names = model.feature_name()
        feature_importance = {feature_names[i]: int(importance[i]) for i in range(len(feature_names))}
    # Sort by importance
    sorted_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    print(f"Predictions shape: {predictions.shape}")
    print(f"Sample predictions: {predictions[:5]}")
    print(f"Feature importance JSON:")
    print(json.dumps(sorted_features, indent=2))

if __name__ == "__main__":
    main(START_YEAR, TARGET)