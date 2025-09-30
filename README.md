# London Fire Brigade Response Time Prediction
==============================

An MLOps project for predicting London Fire Brigade response times using machine learning with automated pipelines, model tracking, and API deployment.

## Quick Start with Docker

### Prerequisites
- Docker and Docker Compose installed
- 2GB+ available disk space

### Run Everything (3 commands)
```bash
# 1. Clone and navigate
git clone <repository-url>
cd jul25_bmlops_london_fire

# 2. Build and start all services
docker compose up --build -d

# 3. Verify services are running
docker compose ps
```

### Access Services
- FastAPI: http://localhost:8000
- Airflow UI: http://localhost:8081 (admin/admin)
- MLflow UI: http://localhost:5001

### Stop Services
```bash
docker compose down
```

## Project Overview

This project predicts fire brigade response times (AttendanceTimeSeconds and TravelTimeSeconds) using:
- **Ensemble ML Models**: XGBoost + SARIMAX combination
- **Automated ML Pipeline**: Apache Airflow orchestration  
- **Model Management**: MLflow tracking and registry
- **Real-time API**: FastAPI with database-backed predictions
- **Continuous Training**: Hourly model updates with data change detection

## System Architecture

```
Data Sources → Airflow Pipeline → MLflow Registry → FastAPI → Database
     ↓              ↓                    ↓           ↓         ↓
  Raw Data → [Process|Train|Predict] → Models → Endpoints → SQLite
```

**Key Components**:
- **Airflow DAG**: `lfb_unified_pipeline` (hourly execution with subprocess isolation)
- **Prediction Engine**: Standalone module for bulk predictions with database storage
- **API Server**: Simplified FastAPI with consolidated prediction endpoint
- **Database**: SQLite storage for prediction history and model metrics

## API Endpoints

### Training Endpoints
- `POST /train/attendance` - Train AttendanceTimeSeconds model
- `POST /train/travel` - Train TravelTimeSeconds model

### Prediction Endpoints
- `POST /predict` - Unified prediction endpoint (supports both targets, optional database storage)
- `GET /predictions` - Retrieve recent predictions with analysis
- `GET /metrics` - Comprehensive metrics and model performance summary
- `GET /health` - System health and database connectivity status
- `GET /models/info` - Current model information and availability

## Quick Start

### 1. Setup Environment
```bash
# Clone repository
git clone <repository-url>
cd jul25_bmlops_london_fire

# Create and activate conda environment
conda create -n lfb-env python=3.11
conda activate lfb-env

# Install dependencies
pip install -r requirements.txt

# Set environment variables
echo "PROJECT_ROOT=$(pwd)" > .env
```

### 2. Setup Airflow Pipeline
```bash
# Configure Airflow
export AIRFLOW_HOME=$(pwd)/airflow
airflow db migrate

# Start Airflow (development mode)
airflow standalone
```

Access Airflow UI at: http://localhost:8080

### 3. Run FastAPI Server
```bash
# Activate conda environment
conda activate lfb-env

# Start API server
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Access API documentation at: http://localhost:8000/docs

### 4. Manual Model Training
```bash
# Train models individually
python src/models/train_model_xgb.py

# Generate bulk predictions
python src/models/prediction_engine.py
```

## Project Organization
------------

    ├── LICENSE
    ├── README.md          <- The top-level README for developers using this project.
    ├── AIRFLOW_README.md  <- Detailed Airflow pipeline documentation
    ├── requirements.txt   <- Python dependencies for the analysis environment
    ├── setup_airflow_connection.py <- Airflow database setup script
    │
    ├── airflow/           <- Airflow configuration and DAGs
    │   ├── airflow.cfg    <- Airflow configuration
    │   ├── dags/          <- Airflow DAG files
    │   │   └── lfb_unified_pipeline.py <- Main ML pipeline DAG
    │   └── logs/          <- Airflow execution logs
    │
    ├── data/
    │   ├── logs/          <- Data update tracking logs
    │   ├── misc/          <- Supporting data (stations, postcodes, distances)
    │   ├── processed/     <- Clean, ML-ready datasets and train/test splits
    │   ├── raw/           <- Original London Fire Brigade data
    │   └── sql/           <- SQLite databases (predictions, cleaned data)
    │
    ├── models/            <- Trained models, feature importance, and scores
    │   ├── ensemble/      <- Ensemble model artifacts
    │   └── scores/        <- Model evaluation metrics
    │
    ├── mlruns/            <- MLflow tracking data and model registry
    │
    ├── notebooks/         <- Jupyter notebooks for data exploration and modeling
    │   ├── Data_engineering.ipynb    <- Data processing exploration
    │   ├── Data_merge.ipynb          <- Data merging and cleaning
    │   └── lightGBM-modeling.ipynb  <- Model development
    │
    ├── reports/           <- Generated analysis, metrics, and visualizations
    │   └── figures/       <- Generated graphics and model evaluation plots
    │
    └── src/               <- Source code for the project
        ├── __init__.py    <- Makes src a Python module
        │
        ├── app/           <- FastAPI application
        │   └── main.py    <- Simplified API with consolidated prediction endpoint
        │
        ├── data/          <- Data processing and preparation scripts
        │   ├── data_updater.py    <- Check for new data from London Data Store
        │   ├── make_dataset.py    <- Raw data processing and feature engineering
        │   └── prep_data.py       <- Train/test splitting with conditional randomization
        │
        ├── models/        <- Model training and prediction scripts
        │   ├── prediction_engine.py    <- MLflow prediction engine with database storage
        │   ├── train_model_ensemble.py <- Ensemble model training (XGBoost + SARIMAX)
        │   ├── train_model_xgb.py      <- XGBoost model training
        │   ├── run_training.py         <- Unified training pipeline
        │   ├── predict.py              <- Single prediction with trained models
        │   ├── predict_ensemble.py     <- Ensemble prediction
        │   └── mlflow_helpers.py       <- MLflow integration and model management
        │
        ├── features/      <- Feature engineering utilities
        │   └── build_features.py
        │
        ├── misc/          <- Helper functions and utilities
        │   └── helper_functions.py <- Time series preparation, SARIMAX training
        │
        └── visualization/ <- Visualization and reporting scripts
            └── visualize.py

--------

## Data Requirements

To run the pipeline, ensure your `data/raw/` directory contains:
- **data/raw/LFB Incident data from 2018 onwards.csv**
- **data/raw/LFB Mobilisation data from 2021 - 2024.csv** 
- **data/raw/LFB Mobilisation data from 2025.csv**
- **data/raw/Metadata.xlsx**
- **data/misc/stations_complete.json**
- **data/misc/postcodes_complete.json**
- **data/misc/incident_coords_dists_mid.csv**

Available from:
- [London Fire Brigade Mobilisation Records](https://data.london.gov.uk/dataset/london-fire-brigade-mobilisation-records/)
- [London Fire Brigade Incident Records](https://data.london.gov.uk/dataset/london-fire-brigade-incident-records/)

## Key Features

### Automated ML Pipeline
- **Hourly execution** with data change detection
- **Smart train/test splitting** with conditional randomization
- **Ensemble model training** (XGBoost + SARIMAX)
- **MLflow integration** for model tracking and registry

### Prediction System
- **Bulk prediction generation** with ~1000 predictions per run
- **Database storage** in SQLite with comprehensive metrics
- **Rich API responses** with batch analysis and individual prediction details
- **Continuous updates** every hour via Airflow

### Production Features
- **Model versioning** and automatic production deployment via MLflow
- **Health monitoring** and system status endpoints
- **Subprocess isolation** preventing Airflow hanging issues
- **Consolidated API** with simplified endpoint structure
- **Scalable architecture** ready for container deployment

## Documentation

- **[Airflow Pipeline Guide](AIRFLOW_README.md)** - Detailed pipeline setup and monitoring
- **API Documentation** - Available at `/docs` when running FastAPI server
- **Model Documentation** - See MLflow experiments at `http://localhost:5000`

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>