import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

START_YEAR=2023
target_columns = ['AttendanceTimeSeconds', 'TravelTimeSeconds']
TARGET = target_columns[0]

def main(START_YEAR, TARGET): 
    print(f"\nPreparing data for target variable: {TARGET}")
    processed_data_path = "data/processed/"
    df = pd.read_csv(processed_data_path + f'df_cleaned_from_{START_YEAR}.csv')
    print(f"Original dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # 1. Handle categorical variables (encode string columns)
    # categorical_cols = ['Resource_Code', 'DeployedFromStation_Code', 'DeployedFromLocation', 
    #                 'PropertyCategory', 'Postcode_district', 'IncGeo_BoroughCode', 
    #                 'FirstPumpArriving_DeployedFromStation']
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

    numerical_features = ['CalYear', 'MonthOfCall', 'DayOfCall', 'WeekdayOfCall', 'HourOfCall',
                        'NumStationsWithPumpsAttending', 'NumPumpsAttending',
                        'IsUKHoliday', 'RushHourFlag', 'haversine_dist_km', 'est_route_dist']

    # Encoded categorical features
    encoded_features = [f'{col}_encoded' for col in categorical_cols if col in df.columns]

    # All features for training
    feature_columns = numerical_features + encoded_features
    print(f"Features: {len(feature_columns)}")
    print(f"Numerical: {len(numerical_features)}, Encoded categorical: {len(encoded_features)}")

    # Remove outliers (attendance time > 30 minutes might be errors)
    initial_size = len(df)
    df = df[df[TARGET] <= 1200]  # 30 minutes = 1800 seconds
    print(f"Removed {initial_size - len(df)} outliers (>30min response time)")

    split_index = int(len(df) * 0.8)
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    X_train = train_df[feature_columns +['DateOfCall_dt']]
    y_train = train_df[TARGET]
    X_test = test_df[feature_columns+ ['DateOfCall_dt']] 
    y_test = test_df[TARGET]

    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Train period: {train_df['CalYear'].min()}-{train_df['CalYear'].max()}")
    print(f"Test period: {test_df['CalYear'].min()}-{test_df['CalYear'].max()}")

    #print(f"Features used for training: {X_train.columns.tolist()}")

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
    print(f"\nSaved processed to separate files in {processed_data_path}")

if __name__ == "__main__":
    main(START_YEAR, TARGET)