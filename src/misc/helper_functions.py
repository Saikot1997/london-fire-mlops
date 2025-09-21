import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')


TARGET = 'AttendanceTimeSeconds' # 'TravelTimeSeconds'

def prepare_time_series_data2(X_data, y_data, date_column='DateOfCall_dt'):
    """Prepare data for SARIMAX model with datetime index (date already in datetime format)"""
    print("Preparing and cleaning time series data for SARIMAX...")
    
    X_ts = X_data.copy()
    X_ts = X_data.set_index(date_column)
    y_ts = pd.Series(y_data.iloc[:, 0].values, index=X_ts.index, name=TARGET)
    
    # Clean numeric data for SARIMAX
    print("Cleaning data for time series modeling...")
    # Get numeric columns
    numeric_cols = X_ts.select_dtypes(include=[np.number]).columns
    
    # Check for data quality issues
    nan_count = X_ts[numeric_cols].isnull().sum().sum()
    inf_count = np.isinf(X_ts[numeric_cols]).sum().sum()

    if nan_count > 0 or inf_count > 0:
        print(f"  Found {nan_count} NaN and {inf_count} infinite values - cleaning...")
        # replace infinite values with NaN
        X_ts[numeric_cols] = X_ts[numeric_cols].replace([np.inf, -np.inf], np.nan)
        # forward fill then backward fill for time series continuity
        X_ts[numeric_cols] = X_ts[numeric_cols].ffill().bfill()
        # cleanup with median for any remaining NaNs
        for col in numeric_cols:
            if X_ts[col].isnull().any():
                median_val = X_ts[col].median()
                if pd.isna(median_val):
                    median_val = 0
                X_ts[col] = X_ts[col].fillna(median_val)
    
    # Clean target variable
    if y_ts.isnull().any():
        print("  Cleaning target variable...")
        y_ts = y_ts.ffill().bfill()
        if y_ts.isnull().any():
            y_ts = y_ts.fillna(y_ts.median())



    # validation
    final_nan_x = X_ts[numeric_cols].isnull().sum().sum()
    final_inf_x = np.isinf(X_ts[numeric_cols]).sum().sum()
    final_nan_y = y_ts.isnull().sum()
    
    if final_nan_x == 0 and final_inf_x == 0 and final_nan_y == 0:
        print("  ✓ Data cleaning completed successfully")
    else:
        print(f"  WARNING: After cleaning - X: {final_nan_x} NaN, {final_inf_x} inf | y: {final_nan_y} NaN")
    
    return X_ts, y_ts

def prepare_time_series_data(X_data, y_data, date_column='DateOfCall_dt'):
    """Prepare data for SARIMAX model with datetime index"""
    print("Preparing and cleaning time series data for SARIMAX...")
    
    X_ts = X_data.copy()
    X_ts = X_ts.set_index(date_column)
    y_ts = pd.Series(y_data.iloc[:, 0].values, index=X_ts.index, name=TARGET)
    
    # Simple, robust data cleaning
    numeric_cols = X_ts.select_dtypes(include=[np.number]).columns
    
    # Replace infinite values with NaN, then fill with median
    for col in numeric_cols:
        X_ts[col] = X_ts[col].replace([np.inf, -np.inf], np.nan)
        median_val = X_ts[col].median()
        if pd.isna(median_val):
            median_val = 0
        X_ts[col] = X_ts[col].fillna(median_val)
    
    # Clean target variable
    y_ts = y_ts.replace([np.inf, -np.inf], np.nan)
    y_ts = y_ts.fillna(y_ts.median())
    
    print("Data cleaning completed successfully")
    return X_ts, y_ts


def train_sarimax_model(X_train_ts, y_train_ts,  max_features=10):
    print("Training SARIMAX model...")
    
    # Select top features for SARIMAX (to avoid overfitting)
    numeric_features = X_train_ts.select_dtypes(include=[np.number]).columns

    exog_features = numeric_features[:max_features] if len(numeric_features) > max_features else numeric_features
    
    X_exog = X_train_ts[exog_features]
    
    # Simple SARIMAX model
    sarimax_model = SARIMAX(
        y_train_ts,
        exog=X_exog,
        order=(1, 0, 1),           # ARIMA order (p,d,q)
        #order=(2, 1, 2),
        seasonal_order=(1, 0, 1, 7), # Weekly pattern but no seasonal differencing
        trend='c',
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    sarimax_fitted = sarimax_model.fit(disp=False)
    
    print("SARIMAX model trained successfully!")
    return sarimax_fitted, exog_features