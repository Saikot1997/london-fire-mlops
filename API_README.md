# London Fire Brigade API Documentation

FastAPI web service for London Fire Brigade response time prediction system.

## Overview

The API provides endpoints for model training, prediction generation, and prediction data retrieval. It integrates with MLflow for model management and SQLite for prediction storage.

## Base URL

```
http://localhost:8000
```

## Setup and Running

### Prerequisites
- Python 3.11 with conda environment `lfb-env`
- All dependencies from `requirements.txt` installed
- MLflow models trained and registered
- PROJECT_ROOT environment variable set

### Starting the Server
```bash
# Activate conda environment
conda activate lfb-env

# Start server from project root
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### API Documentation
Interactive documentation available at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API Endpoints

### Health and Status

#### `GET /`
Basic health check endpoint.

**Response:**
```json
{
  "message": "Fire Brigade Response Time Predictor API"
}
```

#### `GET /health`
System health and database connectivity status.

**Response:**
```json
{
  "status": "healthy",
  "total_predictions": 24567,
  "recent_predictions_24h": 1023,
  "database_accessible": true
}
```

### Model Information

#### `GET /models/info`
Get information about available MLflow models.

**Response:**
```json
{
  "models": [
    {
      "name": "FirePredictionModel_AttendanceTimeSeconds",
      "target": "AttendanceTimeSeconds", 
      "version": "3",
      "stage": "Production",
      "status": "available"
    },
    {
      "name": "FirePredictionModel_TravelTimeSeconds",
      "target": "TravelTimeSeconds",
      "version": "2", 
      "stage": "Staging",
      "status": "available"
    }
  ]
}
```

### Training Endpoints

#### `POST /train/attendance`
Train AttendanceTimeSeconds prediction model.

**Request Body:**
```json
{
  "start_year": 2021,
  "target": "AttendanceTimeSeconds"
}
```

**Response:**
```json
{
  "message": "Attendance model trained successfully: model_info_details"
}
```

#### `POST /train/travel`
Train TravelTimeSeconds prediction model.

**Request Body:**
```json
{
  "start_year": 2021,
  "target": "TravelTimeSeconds" 
}
```

**Response:**
```json
{
  "message": "Travel model trained successfully: model_info_details"
}
```

### Prediction Endpoints

#### `POST /predict`
Unified prediction endpoint supporting both targets with optional database storage.

**Request Body:**
```json
{
  "target": "AttendanceTimeSeconds",
  "start_year": 2023,
  "max_predictions": 100,
  "store_results": true
}
```

**Parameters:**
- `target`: "AttendanceTimeSeconds" or "TravelTimeSeconds"
- `start_year`: Year for test data (default: 2023)
- `max_predictions`: Maximum number of predictions (default: 100)
- `store_results`: Whether to store in database (default: true)

**Response (with storage):**
```json
{
  "status": "success",
  "predictions_generated": 100,
  "predictions_stored": 100,
  "model": "FirePredictionModel_AttendanceTimeSeconds v3",
  "performance": {
    "mae_seconds": 45.23,
    "mae_minutes": 0.75,
    "rmse_seconds": 67.89,
    "mape_percentage": 12.34
  },
  "storage_info": {
    "database": "model_predictions.db",
    "table": "model_predictions",
    "timestamp": "2025-09-25T14:30:22"
  }
}
```

**Response (without storage):**
```json
{
  "status": "success",
  "predictions_generated": 100,
  "model": "FirePredictionModel_AttendanceTimeSeconds v3",
  "performance": {
    "mae_seconds": 45.23,
    "mae_minutes": 0.75,
    "rmse_seconds": 67.89,
    "mape_percentage": 12.34
  },
  "note": "Results not stored in database (store_results=false)"
}
```

### Prediction Data Retrieval

#### `GET /predictions`
Get recent predictions with detailed analysis.

**Query Parameters:**
- `limit`: Maximum number of predictions (default: 100)

**Response:**
```json
{
  "status": "success",
  "count": 100,
  "batch_analysis": {
    "average_error_seconds": 42.15,
    "average_error_minutes": 0.70,
    "best_prediction_error": 5.23,
    "worst_prediction_error": 156.78
  },
  "predictions": [
    {
      "timestamp": "2025-09-25T14:30:22",
      "model": {
        "name": "FirePredictionModel_AttendanceTimeSeconds",
        "version": "3"
      },
      "prediction": {
        "value_seconds": 245.67,
        "value_minutes": 4.09
      },
      "actual": {
        "value_seconds": 267.43,
        "value_minutes": 4.46
      },
      "accuracy": {
        "absolute_error": 21.76,
        "percentage_error": 8.14,
        "accuracy_percentage": "91.9%"
      },
      "features": [
        {
          "name": "incident_type",
          "importance": 0.234,
          "value": "Fire"
        }
      ]
    }
  ]
}
```

#### `GET /metrics`
Comprehensive metrics and model performance summary.

**Response:**
```json
{
  "status": "success",
  "data": {
    "batch_metrics": {
      "mae_seconds": 45.67,
      "rmse_seconds": 78.23,
      "mape_percentage": 13.45,
      "mae_minutes": 0.76,
      "rmse_minutes": 1.30
    },
    "model_info": {
      "name": "FirePredictionModel_AttendanceTimeSeconds",
      "version": "3",
      "last_prediction": "2025-09-25T14:30:22"
    },
    "recent_prediction_analysis": {
      "predicted_minutes": 4.09,
      "actual_minutes": 4.46,
      "error_minutes": 0.36,
      "recent_prediction_accuracy": "91.9%",
      "recent_error_seconds": "21.76s",
      "model_performance_trend": "Latest individual prediction vs batch average"
    }
  }
}
```

## Error Responses

All endpoints return consistent error responses:

```json
{
  "detail": "Error description"
}
```

Common HTTP status codes:
- `400`: Bad Request (invalid parameters)
- `500`: Internal Server Error (processing failed)

## Database Integration

### Storage Location
Predictions are stored in SQLite database: `data/sql/model_predictions.db`

### Database Schema
```sql
CREATE TABLE model_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_timestamp TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT,
    predicted_time REAL NOT NULL,
    actual_time REAL,
    absolute_error REAL,
    percentage_error REAL,
    mae REAL,
    rmse REAL, 
    mape REAL,
    top_5_features TEXT  -- JSON string with feature importance
);
```

## Usage Examples

### Generate and Store Predictions
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "target": "AttendanceTimeSeconds",
    "start_year": 2023,
    "max_predictions": 50,
    "store_results": true
  }'
```

### Get Recent Predictions
```bash
curl "http://localhost:8000/predictions?limit=10"
```

### Check System Health
```bash
curl "http://localhost:8000/health"
```

### Train Model
```bash
curl -X POST "http://localhost:8000/train/attendance" \
  -H "Content-Type: application/json" \
  -d '{
    "start_year": 2021,
    "target": "AttendanceTimeSeconds"
  }'
```

## Architecture Integration

### MLflow Integration
- Loads production models from MLflow registry
- Supports both XGBoost and PyFunc model formats
- Automatic fallback for model loading errors

### Airflow Integration
- API endpoints are used by Airflow DAG for automated predictions
- Database stores predictions generated by hourly pipeline
- Provides monitoring endpoints for pipeline health checks

### PredictionEngine Integration
- Uses `PredictionEngine` class for consistent prediction generation
- Handles data loading, model inference, and result storage
- Provides both stored and non-stored prediction modes

## Development Notes

### Model Requirements
Models must be registered in MLflow with naming convention:
- `FirePredictionModel_AttendanceTimeSeconds`
- `FirePredictionModel_TravelTimeSeconds`

### Testing
Use the `/docs` endpoint for interactive API testing with Swagger UI.

### Logging
All endpoints include error logging and request tracking for debugging.

### Performance
- Database queries are optimized with appropriate indexes
- Model loading is cached where possible
- Large result sets are paginated