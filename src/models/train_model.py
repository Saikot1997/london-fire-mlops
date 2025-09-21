import lightgbm as lgb
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

START_YEAR = 2023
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
    params = {
    # Only non-default values
    'num_leaves': 30,               # More leaves for complex patterns (default: 31)
    'feature_fraction': 0.8,        # Feature sampling (default: 1.0)
    'bagging_fraction': 0.8,        # Row sampling (default: 1.0)  
    'bagging_freq': 5,              # Enable bagging (default: 0)
    'lambda_l1': 0.2,               # L1 regularization (default: 0.0)
    'lambda_l2': 0.2,               # L2 regularization (default: 0.0)
    'min_data_in_leaf': 200,         # Higher for large dataset (default: 20)
    'random_state': 42,             # Reproducibility (default: None)
    'n_jobs': -1                    # Use all CPU cores (default: 0)
    }
    X_train = X_train.drop(columns=['DateOfCall_dt'])
    X_test = X_test.drop(columns=['DateOfCall_dt'])
    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    # Train model
    print("\nTraining LightGBM model...")
    model1 = lgb.train(
        params,
        train_data,
        num_boost_round=3000,
        valid_sets=[train_data, valid_data],
        valid_names=['train', 'eval'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=100),
            lgb.log_evaluation(period=100)
        ]
    )

    # Evaluate model
    y_pred = model1.predict(X_test, num_iteration=model1.best_iteration)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\nEvaluation metrics:")
    print(f"MAE: {mae}")
    print(f"RMSE: {rmse}")
    print(f"R2: {r2}")

    # Save model
    model_path = f"models/lgbm_model_{''.join([char for char in TARGET if char.isupper()])}.txt"
    model1.save_model(model_path)
    print(f"\nModel saved to {model_path}")
    return mae, rmse, r2

if __name__ == "__main__":
    main(START_YEAR, TARGET)