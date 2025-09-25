import pandas as pd
import numpy as np
import glob
import random
import os
from sklearn.preprocessing import LabelEncoder
import json

START_YEAR = 2023
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[0]

def chronological_split(dataframe, train_ratio):
    """Split dataframe chronologically by time"""
    total_len = len(dataframe)
    train_len = int(total_len * train_ratio)
    train_df = dataframe.iloc[:train_len].copy()
    test_df = dataframe.iloc[train_len:].copy()
    return train_df, test_df

def main(START_YEAR, TARGET, use_fixed_seed=False): 
    """
    Main data preparation function with conditional randomization
    
    Args:
        START_YEAR: Year to start data processing from
        TARGET: Target variable to prepare data for
        use_fixed_seed: If True, use fixed seed for reproducible train/test split 
                       (typically when data was updated). If False, use random split.
    """
    print(f"\nPreparing data for target variable: {TARGET}")
    print(f"Randomization mode: {'Fixed seed (reproducible)' if use_fixed_seed else 'Random split'}")
    
    processed_data_path = os.path.join(os.getcwd(), "data", "processed/")
    
    # Load cleaned data
    df = pd.read_csv(processed_data_path + f'df_cleaned_from_{START_YEAR}.csv')
    print(f"Original dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # 1. Handle categorical variables (encode string columns)
    categorical_cols = ['Resource_Code', 'IncGeo_BoroughCode','Postcode_district',
                        'FirstPumpArriving_DeployedFromStation','IncidentStationGround']

    # Create label encoders for categorical variables
    label_encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
            print(f"Encoded {col}: {df[col].nunique()} unique values")

    # Define feature columns
    numerical_features = ['CalYear', 'MonthOfCall', 'DayOfCall', 'WeekdayOfCall', 'HourOfCall',
                        'NumStationsWithPumpsAttending', 'NumPumpsAttending',
                        'IsUKHoliday', 'RushHourFlag', 'haversine_dist_km', 'est_route_dist']

    encoded_features = [f'{col}_encoded' for col in categorical_cols if col in df.columns]
    feature_columns = numerical_features + encoded_features
    
    print(f"Features: {len(feature_columns)}")
    print(f"Numerical: {len(numerical_features)}, Encoded categorical: {len(encoded_features)}")

    # Remove outliers (attendance time > 20 minutes might be errors)
    initial_size = len(df)
    df = df[df[TARGET] <= 1200]  # 20 minutes = 1200 seconds
    print(f"Removed {initial_size - len(df)} outliers (>20min response time)")
    
    num_rows=50000
    df = df.tail(num_rows)

    # TRAIN/TEST SPLITTING WITH CONDITIONAL RANDOMIZATION
    
    # # Delete old test/train files
    # for pattern in ["train*_from_*.csv", "test*_from_*.csv", "*train*ATS.csv", "*train*TTS.csv", "*test*ATS.csv", "*test*TTS.csv"]:
    #     for file_path in glob.glob(os.path.join(processed_data_path, pattern)):
    #         os.remove(file_path)

    # Create chronological split with conditional randomization
    if use_fixed_seed:
        # Fixed seed when data was updated - ensures reproducible results
        random.seed(42)
        np.random.seed(42)
        train_ratio = 0.8  # Fixed ratio for consistency when data is updated
        print(f"Using fixed seed and train ratio: {train_ratio}")
    else:
        # Random split when no data update - allows for experimentation
        train_ratio = round(random.uniform(0.6, 0.9), 2)
        print(f"Using random train ratio: {train_ratio}")
    
    test_ratio = round(1 - train_ratio, 2)
    
    # Split the data chronologically
    train_df, test_df = chronological_split(df, train_ratio=train_ratio)
    
    # Extract features and targets
    X_train = train_df[feature_columns + ['DateOfCall_dt']]
    y_train = train_df[TARGET]
    X_test = test_df[feature_columns + ['DateOfCall_dt']] 
    y_test = test_df[TARGET]

    # Save train/test metadata
    split_info = {
        "train_ratio": train_ratio,
        "test_ratio": test_ratio,
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "split_date": pd.Timestamp.now().isoformat(),
        "target": TARGET,
        "start_year": START_YEAR,
        "use_fixed_seed": use_fixed_seed,
        "randomization_mode": "fixed_seed" if use_fixed_seed else "random"
    }
    
    with open(processed_data_path + f'split_info_{START_YEAR}_{TARGET[:3]}.json', 'w') as f:
        json.dump(split_info, f, indent=2)

    # Save ML-ready format (X, y splits) with standard names
    if TARGET == 'AttendanceTimeSeconds':
        X_train.to_csv(processed_data_path + f'X_train_{START_YEAR}_ATS.csv', index=False)
        y_train.to_csv(processed_data_path + f'y_train_{START_YEAR}_ATS.csv', index=False)
        X_test.to_csv(processed_data_path + f'X_test_{START_YEAR}_ATS.csv', index=False)
        y_test.to_csv(processed_data_path + f'y_test_{START_YEAR}_ATS.csv', index=False)
    elif TARGET == 'TravelTimeSeconds':
        X_train.to_csv(processed_data_path + f'X_train_{START_YEAR}_TTS.csv', index=False)
        y_train.to_csv(processed_data_path + f'y_train_{START_YEAR}_TTS.csv', index=False)
        X_test.to_csv(processed_data_path + f'X_test_{START_YEAR}_TTS.csv', index=False)
        y_test.to_csv(processed_data_path + f'y_test_{START_YEAR}_TTS.csv', index=False)
    else:
        raise ValueError("TARGET must be either 'AttendanceTimeSeconds' or 'TravelTimeSeconds'")

if __name__ == "__main__":
    main(START_YEAR, TARGET)