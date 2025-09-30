# ML Models Directory

## Training Scripts

- `run_training.py` - Main training pipeline (XGBoost + SARIMAX ensemble)
- `train_model_xgb.py` - XGBoost model training with hyperparameter tuning
- `train_model_ensemble.py` - Ensemble model combining XGBoost and SARIMAX

## Prediction Components

- `prediction_engine.py` - PredictionEngine class for consistent predictions
- `predict.py` - Single prediction interface using trained models

## MLflow Integration

- `mlflow_helpers.py` - MLflow logging and model registration utilities

## Usage

### Training
```bash
python src/models/run_training.py
```

### Prediction
```bash
python src/models/predict.py
```

All models are automatically registered in MLflow and accessible via the FastAPI endpoints.