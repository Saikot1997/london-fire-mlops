# Airflow ML Pipeline - London Fire Brigade

This document explains the Airflow setup for automating the London Fire Brigade ML pipeline.

## Overview

The pipeline consists of two main DAGs that work together:
- **Data Pipeline**: Checks for data updates hourly
- **Training Pipeline**: Trains models when new data is detected

## Pipeline Architecture

```
Data DAG (hourly) → Training DAG (on-demand)
```

### Data Pipeline (`lfb_data_pipeline`)
**Schedule**: `0 */4 * * *`
**Purpose**: Check for data updates and process raw data

**Tasks**:
1. `check_and_process_data` - Uses `data_updater.py` to check for new data from London Data Store
2. `conditional_trigger` - Only proceeds if data was updated
3. `trigger_training` - Triggers the training pipeline

**Key Logic**:
- Calls `check_and_update_data()` which returns `True`/`False`
- If `True`: Runs `make_dataset.py` and triggers training
- If `False`: Skips training trigger (saves compute)

### Training Pipeline (`lfb_training_pipeline`)
**Schedule**: `None` (only triggered by data pipeline) /// in the end but now (twice per day)
**Purpose**: Train ML models when new data is available

**Tasks**:
1. `prepare_data` - Runs `prep_data.py` to create train/test splits
2. `train_lgbm` - Trains LightGBM model using `train_model.py`
3. `train_ensemble` - Trains XGBoost+SARIMAX ensemble using `train_model_ensemble.py`
4. `register_best_model` - Compares models and registers best one to MLflow
5. `single_prediction` - Makes predictions using `predict.py`

## Setup

### 1. Environment Setup
```bash
# Install Airflow with recommended extras
pip install "apache-airflow[celery,redis,postgres,mysql,ssh]==2.8.0" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.8.0/constraints-3.11.txt"

# Set PROJECT_ROOT in your .env file
echo "PROJECT_ROOT=$(pwd)" > .env
```

### 2. Airflow Configuration
```bash
# Create airflow directory structure
mkdir -p airflow/dags airflow/logs

# Copy DAG files to airflow/dags/
cp data_pipeline_dag.py airflow/dags/
cp training_pipeline_dag.py airflow/dags/

# Initialize Airflow
export AIRFLOW_HOME=/path/to/your/airflow
airflow db init
airflow users create --username admin --firstname Admin --lastname User --role Admin --email admin@example.com
```

### 3. Start Airflow
```bash
# Terminal 1: Start scheduler
airflow scheduler

# Terminal 2: Start webserver
airflow webserver --port 8080
```

Access UI at: http://localhost:8080

## Key Concepts

### Data Change Detection
- Uses MD5 hash comparison in `data_updater.py`
- Downloads temp files from London Data Store URLs
- Compares hash of existing vs new file
- Only processes data if content actually changed

### Conditional Triggering
- Uses `AirflowSkipException` to skip tasks cleanly
- Training only runs when new data is detected
- Saves computational resources

### MLflow Integration
- Models are logged and versioned automatically
- Best model comparison between LightGBM and Ensemble
- Production model registration based on metrics

### Error Handling
- Data DAG continues even if URLs return 403 errors
- Failed tasks are marked as "skipped" not "failed"
- Robust logging throughout pipeline

## File Structure
```
airflow/
├── dags/
│   ├── data_pipeline_dag.py          # Hourly data checks
│   └── training_pipeline_dag.py      # Model training
└── logs/                             # Airflow logs

src/
├── data/
│   ├── data_updater.py               # Check for data updates
│   ├── make_dataset.py               # Process raw data
│   └── prep_data.py                  # Create train/test splits
└── models/
    ├── train_model.py                # LightGBM training
    ├── train_model_ensemble.py       # Ensemble training
    ├── predict.py                    # Make predictions
    └── mlflow_helpers.py             # MLflow integration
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

## Troubleshooting

### Common Issues:

**403 Errors from London Data Store**:
- URLs may change frequently
- Pipeline continues with existing data
- Update URLs in `data_updater.py` if needed

**Training DAG not triggering**:
- Check if `check_and_update_data()` returned `True`
- Verify data was actually updated
- Manual trigger available in Airflow UI

**Path Issues**:
- Ensure `PROJECT_ROOT` is set correctly in `.env`
- Check that all Python paths are relative to project root

## Development

### Testing Changes:
1. Use Airflow CLI to test DAGs:
   ```bash
   # Test DAG parsing
   airflow dags test lfb_data_pipeline

   # Test individual task
   airflow tasks test lfb_data_pipeline check_and_process_data 2025-09-21
   ```
2. Manually trigger DAGs in Airflow UI
3. Check logs for detailed execution info
4. Verify MLflow experiments for model tracking

### Adding New Models:
1. Create training function in `src/models/`
2. Add task to training DAG
3. Update model registration logic if needed

## Dependencies

- **Apache Airflow 2.8+**: Workflow orchestration
- **MLflow**: Model tracking and registry
- **London Data Store**: Source of fire brigade data
- **LightGBM/XGBoost**: ML models
- **SARIMAX**: Time series forecasting
- **Python 3.8+**: Runtime environment