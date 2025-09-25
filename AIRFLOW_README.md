# Airflow ML Pipeline - London Fire Brigade

This document explains the Airflow setup for automating the London Fire Brigade ML pipeline.

## Overview

The pipeline consists of a single unified DAG that runs the complete ML workflow:
- **Unified Pipeline**: Check data → Prep data → Train models → Make predictions → Store predictions → Log completion

## Pipeline Architecture

```
Unified DAG (hourly):
check_data_updates → prepare_data → run_training_pipeline → run_prediction → generate_and_store_predictions → log_completion
```

### Unified Pipeline (`lfb_unified_pipeline`)
**Schedule**: `0 * * * *` (every hour)
**Purpose**: Complete ML pipeline from data checking to prediction storage

**Tasks**:
1. `check_updates_and_process_data` - Uses `data_updater.py` to check for new data and processes it if updated
2. `prepare_data` - Runs `prep_data.py` with conditional randomization based on data update status
3. `run_training_pipeline` - Runs complete ensemble training via `run_training.py`
4. `run_prediction` - Makes single predictions using trained models via `predict.py`
5. `generate_and_store_predictions` - Generates bulk predictions using subprocess isolation to prevent hanging
6. `log_completion` - Logs pipeline completion and key metrics

**Key Features**:
- **Subprocess isolation**: Prevents MLflow/Airflow hanging issues in prediction generation
- **Database-backed predictions**: Stores predictions in SQLite with comprehensive metrics
- **Prediction engine integration**: Uses `PredictionEngine` class for consistent predictions
- **Rich prediction data**: Includes model info, accuracy metrics, and feature importance
- **Continuous data growth**: Database accumulates prediction history for analysis trends

## Setup

### 1. Environment Setup
```bash
# Activate the conda environment first
conda activate lfb-env

# Install Airflow with recommended extras (if not already installed)
pip install "apache-airflow[celery,redis,postgres,mysql,ssh]==2.8.0" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.8.0/constraints-3.11.txt"

# Set PROJECT_ROOT in your .env file
echo "PROJECT_ROOT=$(pwd)" > .env
```

### 2. Airflow Configuration
```bash
# Create airflow directory structure
mkdir -p airflow/dags airflow/logs

# Set AIRFLOW_HOME to your project's airflow directory
export AIRFLOW_HOME=$(pwd)/airflow

# Initialize Airflow database
airflow db migrate

# Create admin user (if not already exists)
# airflow users create --username admin --firstname Admin --lastname User --role Admin --email admin@example.com
```

### 3. Start Airflow
```bash
# Use standalone mode for development (integrates all services)
export AIRFLOW_HOME=$(pwd)/airflow
airflow standalone

# Or run services separately:
# Terminal 1: airflow scheduler  
# Terminal 2: airflow webserver --port 8080
```

Access UI at: http://localhost:8080

## Key Concepts

### Smart Train/Test Splitting
- **Data Updated**: Uses fixed seed (42) and 80% train ratio for reproducible results
- **No Data Update**: Uses random seed and 60-90% train ratio for experimentation  
- Controlled via `use_fixed_seed` parameter in `prep_data.py`

### Unified Training Approach  
- Single `run_training.py` handles complete ML pipeline
- Combines XGBoost + SARIMAX ensemble training
- Automatic model registration to MLflow
- Simplified DAG structure with fewer tasks

### Data Change Detection
- Uses MD5 hash comparison with 30-second timeouts
- Downloads from stable London Data Store URLs
- Compares hash of existing vs new file
- Only processes data if content actually changed

### Conditional Triggering
- Uses `AirflowSkipException` to skip tasks cleanly
- Training runs on schedule OR when new data is detected
- Passes `data_was_updated` context to control randomization

### MLflow Integration
- Models are logged and versioned automatically
- Best model comparison between XGBoost and Ensemble
- Production model registration based on metrics
- Model loading for predictions via MLflow model registry

### Prediction Database System
- **SQLite storage**: All predictions stored in `data/sql/model_predictions.db`
- **Comprehensive metrics**: MAE, RMSE, MAPE for each prediction batch
- **Rich metadata**: Model versions, timestamps, feature importance
- **Database growth**: ~1000 predictions per hour, ~24K daily
- **API integration**: FastAPI endpoints serve prediction data

### Error Handling
- Data DAG continues even if URLs return 403 errors
- Failed tasks are marked as "skipped" not "failed"
- Robust logging throughout pipeline

## File Structure
```
airflow/
├── dags/
│   └── lfb_unified_pipeline.py       # Unified ML pipeline (6 tasks)
└── logs/                             # Airflow logs

src/
├── data/
│   ├── data_updater.py               # Check for data updates (simplified, 162 lines)
│   ├── make_dataset.py               # Process raw data
│   └── prep_data.py                  # Create train/test splits (conditional randomization)
├── models/
│   ├── prediction_engine.py          # MLflow prediction engine with database storage and subprocess support
│   ├── run_training.py               # Unified training pipeline (XGB + SARIMAX + MLflow)
│   ├── train_model_ensemble.py       # Ensemble training functions
│   ├── predict.py                    # Make single predictions
│   └── mlflow_helpers.py             # MLflow integration
└── app/
    └── main.py                       # Simplified FastAPI with consolidated prediction endpoint

data/sql/
└── model_predictions.db              # SQLite database with prediction history
```

## Monitoring

### In Airflow UI:
- **Green tasks**: Successful execution
- **Orange tasks**: Skipped (normal when no data updates)
- **Red tasks**: Failed (needs investigation)

### Key Metrics:
- Data update frequency
- Training success rate  
- Model performance metrics in MLflow
- **Prediction database size**: Growing at ~1000 predictions/hour
- **Database health**: Via FastAPI `/predictions/health` endpoint
- **Prediction accuracy**: Real-time metrics via `/predictions/metrics/summary`

## Troubleshooting

### Common Issues:

**Airflow Services**:
- Use `airflow standalone` for development (easier than separate scheduler/webserver)
- Check `airflow dags list` to verify DAGs are parsed correctly
- Services run on ports 8080 (webserver) and 8793/8794 (internal communication)

**Data Update Hanging**:
- Fixed with 30-second timeouts in `data_updater.py`  
- Uses proper headers to avoid 403 errors
- Falls back to known working URLs if validation fails

**Training DAG Issues**:
- Check if data update context is passed correctly (`data_was_updated` parameter)
- Verify `run_training.py` can be imported and executed
- Manual trigger available in Airflow UI for testing

**Environment Issues**:
- **CRITICAL**: Always run `conda activate lfb-env` before any Airflow commands
- Ensure `PROJECT_ROOT` is set correctly in `.env`
- Check that all Python paths are relative to project root
- Set `AIRFLOW_HOME=$(pwd)/airflow` in each terminal session
- Conda environment must be activated for Airflow workers

## Development

### Testing Changes:
1. Use Airflow CLI to test the unified DAG:
   ```bash
   # Test DAG parsing
   airflow dags list | grep lfb_unified_pipeline
   
   # Show task dependencies visually
   airflow dags show lfb_unified_pipeline
   
   # Test individual tasks
   airflow tasks test lfb_unified_pipeline check_updates_and_process_data 2025-09-25
   airflow tasks test lfb_unified_pipeline prepare_data 2025-09-25
   airflow tasks test lfb_unified_pipeline run_training_pipeline 2025-09-25
   airflow tasks test lfb_unified_pipeline generate_and_store_predictions 2025-09-25
   ```
2. Manually trigger DAG in Airflow UI
3. Check logs for detailed execution info and data update status
4. Verify MLflow experiments for model tracking
5. **Monitor prediction database**: Use FastAPI endpoints for database health
6. **Check prediction quality**: Access `/predictions/metrics/summary` for latest model performance

### API Monitoring
```bash
# Start FastAPI server (separate terminal, from project root)
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload

# Check system health
curl http://localhost:8000/health

# Get latest predictions with analysis
curl http://localhost:8000/predictions?limit=10

# Get comprehensive metrics
curl http://localhost:8000/metrics
```

### Key Changes Made:
- **Unified DAG**: Combined data and training pipelines into single workflow
- **Subprocess isolation**: Prevents Airflow hanging when running MLflow predictions
- **Database-backed predictions**: Added SQLite storage for prediction history
- **Prediction engine**: Standalone module for bulk prediction generation with subprocess support
- **Simplified API**: Consolidated FastAPI endpoints for easier maintenance
- **6-task structure**: check_data → prep_data → training → prediction → store_predictions → logging
- **Hourly execution**: Runs every hour to catch data updates and generate fresh predictions
- **Rich prediction data**: Comprehensive metrics, model info, and feature importance stored

## Dependencies

- **Apache Airflow 2.8+**: Workflow orchestration
- **MLflow**: Model tracking and registry
- **FastAPI**: API endpoints for prediction access
- **SQLite**: Database for prediction storage (`data/sql/model_predictions.db`)
- **London Data Store**: Source of fire brigade data
- **LightGBM/XGBoost**: ML models
- **SARIMAX**: Time series forecasting
- **Python 3.8+**: Runtime environment

## Database Schema

The prediction database (`data/sql/model_predictions.db`) contains:
```sql
CREATE TABLE model_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_timestamp TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT,
    predicted_value REAL NOT NULL,
    actual_value REAL,
    absolute_error REAL,
    percentage_error REAL,
    mae REAL,
    rmse REAL,
    mape REAL,
    feature_data TEXT  -- JSON string with input features
);
```

**Growth Rate**: ~1000 records per hour, ~24K daily, ~8.7M annually