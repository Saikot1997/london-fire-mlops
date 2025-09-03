import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

START_YEAR = 2021
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[0]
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
    
    X_train = X_train.drop(columns=['DateOfCall_dt'])
    X_test = X_test.drop(columns=['DateOfCall_dt'])
    # Convert DataFrames to Series for target variables
    y_train = y_train.iloc[:, 0]
    y_test = y_test.iloc[:, 0]
    
    # XGBoost parameters (converted from LightGBM)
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

    # Create XGBoost model
    model = xgb.XGBRegressor(
        n_estimators=3000,
        early_stopping_rounds=100,
        eval_metric='rmse',
        **params
    )

    # Train model with validation
    print("\nTraining XGBoost model...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=100
    )

    # Evaluate model
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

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
    model_path = f"models/xgb_model_{''.join([char for char in TARGET if char.isupper()])}.pkl"

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\nModel saved to {model_path}")
    return mae, rmse, r2

if __name__ == "__main__":
    main(START_YEAR, TARGET)