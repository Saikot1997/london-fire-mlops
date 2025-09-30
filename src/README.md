# Source Code Structure

## Directories

- `app/` - FastAPI web application
- `data/` - Data processing and preparation scripts  
- `features/` - Feature engineering utilities
- `misc/` - Helper functions and utilities
- `models/` - ML model training and prediction
- `visualization/` - Data visualization tools

## Key Files

### `/app/main.py`
FastAPI application with endpoints for training, prediction, and monitoring.

### `/data/`
- `make_dataset.py` - Process raw LFB data (298K+ records)
- `prep_data.py` - Create train/test splits
- `data_updater.py` - Check for data updates

### `/models/`
- `run_training.py` - Main training pipeline entry point
- `train_model_xgb.py` - XGBoost model training
- `train_model_ensemble.py` - Ensemble model creation
- `prediction_engine.py` - Centralized prediction logic
- `predict.py` - Single prediction interface

### `/misc/`
- `helper_functions.py` - Common utility functions
- `prediction_helpers.py` - Prediction-specific utilities

## Usage

All modules expect PROJECT_ROOT environment variable to be set to the repository root directory.