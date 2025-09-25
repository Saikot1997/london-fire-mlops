import sys
import pandas as pd
import numpy as np
import pickle
import os
import logging
from pathlib import Path
from typing import Tuple, Dict, Any
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Fix paths for DAG context
project_root = Path(os.getenv('PROJECT_ROOT', os.getcwd()))
os.chdir(project_root)  # Ensure consistent working directory

# More robust import handling
sys.path.insert(0, str(project_root / 'src'))
try:
    from models.train_model_xgb import train_xgb
    from models.mlflow_helpers import log_and_register_ensemble_model
    from misc.helper_functions import prepare_time_series_data, train_sarimax_model
except ImportError as e:
    logger.error(f"Import error: {e}")
    # Fallback to absolute imports
    sys.path.append(str(project_root / 'src' / 'models'))
    sys.path.append(str(project_root / 'src' / 'misc'))
    from train_model_xgb import train_xgb
    from mlflow_helpers import log_and_register_ensemble_model
    from src.misc.helper_functions import prepare_time_series_data, train_sarimax_model

# Configuration constants
TARGET_SUFFIXES = {
    "AttendanceTimeSeconds": "ATS",
    "TravelTimeSeconds": "TTS"
}

VALID_TARGETS = list(TARGET_SUFFIXES.keys())

def train_ensemble_single_target(start_year, target, xgb_weight=0.6, sarimax_top_n=5):
    """
    Train an XGB + SARIMAX ensemble for a single target.
    Uses only top XGB features for SARIMAX to reduce memory usage.
    Returns XGB model, SARIMAX model, and ensemble metrics.
    """
    logger.info(f"Starting ensemble training for target: {target}, year: {start_year}")
    
    # Input validation
    if target not in VALID_TARGETS:
        raise ValueError(f"Invalid target '{target}'. Must be one of: {VALID_TARGETS}")
    
    suffix = TARGET_SUFFIXES[target]
    processed_data_path = os.path.join(project_root, "data", "processed")

    try:
        # Load training data with error handling
        logger.info("Loading training data...")
        data_files = [
            f"{processed_data_path}/X_train_{start_year}_{suffix}.csv",
            f"{processed_data_path}/y_train_{start_year}_{suffix}.csv", 
            f"{processed_data_path}/X_test_{start_year}_{suffix}.csv",
            f"{processed_data_path}/y_test_{start_year}_{suffix}.csv"
        ]
        
        # Check if all required files exist
        for file_path in data_files:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Required data file not found: {file_path}")
        
        X_train_full = pd.read_csv(data_files[0])
        y_train = pd.read_csv(data_files[1])
        X_test_full = pd.read_csv(data_files[2])
        y_test = pd.read_csv(data_files[3])
        
        logger.info(f"Loaded data shapes - X_train: {X_train_full.shape}, X_test: {X_test_full.shape}")
        
    except Exception as e:
        logger.error(f"Error loading training data: {e}")
        raise

    try:
        # Train XGB
        logger.info("Training XGBoost model...")
        xgb_model, metrics_xgb = train_xgb(start_year, target)
        
    except Exception as e:
        logger.error(f"Error training XGBoost model: {e}")
        raise

    try:
        # Prepare SARIMAX data (keep date column)
        logger.info("Preparing time series data...")
        X_train_ts, y_train_ts = prepare_time_series_data(X_train_full, y_train)
        X_test_ts, y_test_ts = prepare_time_series_data(X_test_full, y_test)

        # Reduce SARIMAX features to top N XGB features
        importance_path = os.path.join(project_root, "models", f"feature_importance_{target}.csv")
        if not os.path.exists(importance_path):
            raise FileNotFoundError(f"Feature importance file not found: {importance_path}")
            
        importance_df = pd.read_csv(importance_path)
        top_features = importance_df['feature'].head(sarimax_top_n).tolist()
        logger.info(f"Using top {len(top_features)} features for SARIMAX")

        X_train_ts_reduced = X_train_ts[top_features]
        X_test_ts_reduced = X_test_ts[top_features]

        # Train SARIMAX on reduced features
        logger.info("Training SARIMAX model...")
        sarimax_model, sarimax_features = train_sarimax_model(X_train_ts_reduced, y_train_ts)
        
    except Exception as e:
        logger.error(f"Error in SARIMAX preparation/training: {e}")
        raise

    try:
        # Log ensemble model and metrics
        logger.info("Logging ensemble model to MLflow...")
        ensemble_metrics = log_and_register_ensemble_model(
            xgb_model=xgb_model,
            sarimax_model=sarimax_model,
            sarimax_features=sarimax_features,
            X_test=X_test_full,  # Keep full X_test for ensemble predictions
            y_test=y_test,
            TARGET=target,
            xgb_weight=xgb_weight
        )

        # Save models locally
        models_dir = os.path.join(project_root, "models", "ensemble")
        os.makedirs(models_dir, exist_ok=True)
        
        xgb_path = os.path.join(models_dir, f"xgb_model_{''.join([c for c in target if c.isupper()])}.pkl")
        sarimax_path = os.path.join(models_dir, f"sarimax_model_{''.join([c for c in target if c.isupper()])}.pkl")
        
        with open(xgb_path, "wb") as f:
            pickle.dump(xgb_model, f)
        with open(sarimax_path, "wb") as f:
            pickle.dump(sarimax_model, f)
            
        logger.info(f"Models saved to {models_dir}")
        
    except Exception as e:
        logger.error(f"Error saving models: {e}")
        raise

    logger.info(f"Ensemble training complete for target: {target}")
    return xgb_model, sarimax_model, metrics_xgb, ensemble_metrics


def main(start_year=2023, target='AttendanceTimeSeconds'):
    """
    Main function for compatibility with other modules that import this.
    Wrapper around train_ensemble_single_target.
    """
    return train_ensemble_single_target(start_year, target)


if __name__ == "__main__":
    # Example usage
    START_YEAR = 2023
    TARGET = 'AttendanceTimeSeconds'  # or 'TravelTimeSeconds'
    
    try:
        logger.info(f"Starting training for {TARGET} with year {START_YEAR}")
        train_ensemble_single_target(START_YEAR, TARGET)
        logger.info("Training completed successfully")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise