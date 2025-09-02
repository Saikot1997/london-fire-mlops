import os
#import lightgbm as lgb
#import xgboost as xgb
import numpy as np
import pandas as pd
import json
import pickle
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
#from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.misc.helper_functions import prepare_time_series_data

START_YEAR = 2021
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[0]
processed_data_path = "data/processed/"

sar_model_name = "SARIMAX_model_e1.pkl" # xgb_model.pkl lgbm_model.txt
xgb_model_name = "xgb_model_e2.pkl" # xgb_model.pkl lgbm_model.txt

def main(START_YEAR, TARGET):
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
    

    with open(model_path1, 'rb') as f:
        sarimax_model, sarimax_features = pickle.load(f)
        X_exog_test = X_test_ts[sarimax_features]
        sarimax_preds = sarimax_model.forecast(steps=len(X_test), exog=X_exog_test)
        importance = sarimax_model.feature_importances_
        feature_names = X_test.columns.tolist()
        feature_importance = {feature_names[i]: float(importance[i]) for i in range(len(feature_names))}
        sorted_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        # Evaluate SARIMAX model
        sarimax_mae = mean_absolute_error(y_test_ts, sarimax_preds)
        sarimax_rmse = np.sqrt(mean_squared_error(y_test_ts, sarimax_preds))
        sarimax_r2 = r2_score(y_test_ts, sarimax_preds)

        scores = {
            'SARIMAX Model Evaluation Metrics':
            {
                'MAE': sarimax_mae,
                'RMSE': sarimax_rmse,
                'R2': sarimax_r2
            }
        }
        print(scores)

        os.makedirs("models/scores", exist_ok=True)
        scores_path = "models/scores/sarimax_scores_e1.json"

        with open(scores_path, 'w') as f:
            json.dump(scores, f)
            json.dump(sorted_features, f)
        print(f"\nSARIMAX ensemble model scores saved to {scores_path}")

    with open(model_path2, 'rb') as f:
        xgb_model = pickle.load(f)
        xgb_preds = xgb_model.predict(X_test)
        importance = xgb_model.feature_importances_
        feature_names = X_test.columns.tolist()
        feature_importance = {feature_names[i]: float(importance[i]) for i in range(len(feature_names))}
        sorted_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        # Evaluate XGBoost model
        xgb_mae = mean_absolute_error(y_test, xgb_preds)
        xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
        xgb_r2 = r2_score(y_test, xgb_preds)

        scores = {
            'XGBoost Model Evaluation Metrics':
            {
                'MAE': xgb_mae,
                'RMSE': xgb_rmse,
                'R2': xgb_r2
            }
        }
        print(scores)

        os.makedirs("models/scores", exist_ok=True)
        scores_path = "models/scores/xgb_scores_e2.json"

        with open(scores_path, 'w') as f:
            json.dump(scores, f)
            json.dump(sorted_features, f)

        print(f"\nXGBoost ensemble model scores saved to {scores_path}")

    with open("models/scores/ensemble_model.json", 'w') as f:

        XGB_WEIGHT = 0.6
        SARIMAX_WEIGHT = 1 - XGB_WEIGHT

        ensemble_preds = (XGB_WEIGHT * xgb_preds) + (SARIMAX_WEIGHT * sarimax_preds)

        # Evaluate ensemble model
        ensemble_mae = mean_absolute_error(y_test, ensemble_preds)
        ensemble_rmse = np.sqrt(mean_squared_error(y_test, ensemble_preds))
        ensemble_r2 = r2_score(y_test, ensemble_preds)
        scores = {
            'Ensemble Model Evaluation Metrics':
            {
                'MAE': ensemble_mae,
                'RMSE': ensemble_rmse,
                'R2': ensemble_r2
            }
        }
        print(scores)

        pickle.dump(scores, f)

if __name__ == "__main__":
    main(START_YEAR, TARGET)