from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os
import pandas as pd
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..', '..')
sys.path.append(os.path.join(project_root, 'src'))
sys.path.append(os.path.join(project_root, 'src', 'models'))

from train_model_xgb import train_xgb
from train_model_ensemble import main as train_ensemble_main
from prediction_engine import PredictionEngine

app = FastAPI(title="Fire Brigade Response Time Predictor")


class TrainingRequest(BaseModel):
    start_year: int = 2021
    target: str = "AttendanceTimeSeconds"


class PredictionRequest(BaseModel):
    target: str = "AttendanceTimeSeconds"
    start_year: int = 2023
    max_predictions: int = 100
    store_results: bool = True


def get_db_connection():
    project_root = os.getenv('PROJECT_ROOT', '.')
    db_path = f'{project_root}/data/sql/model_predictions.db'
    return sqlite3.connect(db_path)


def load_production_model(target: str):
    try:
        model_name = f"FirePredictionModel_{target}"
        client = MlflowClient()
        
        try:
            latest_version = client.get_latest_versions(model_name, stages=["Production", "Staging"])
            if not latest_version:
                latest_version = client.get_latest_versions(model_name, stages=["None"])
            
            if latest_version:
                model_version = latest_version[0].version
                model_uri = f"models:/{model_name}/{model_version}"
                
                try:
                    import mlflow.xgboost
                    model = mlflow.xgboost.load_model(model_uri)
                except:
                    model = mlflow.pyfunc.load_model(model_uri)
                    
                return model
            else:
                raise Exception(f"No model versions found for {model_name}")
                
        except Exception as e:
            raise FileNotFoundError(f"No model found for {target}: {str(e)}")
            
    except Exception as e:
        raise FileNotFoundError(f"Error loading model for {target}: {str(e)}")

@app.get("/")
def hello():
    return {"message": "Fire Brigade Response Time Predictor API"}


@app.post("/train/attendance")
def train_attendance_model(request: TrainingRequest):
    try:
        out = train_xgb(request.start_year, "AttendanceTimeSeconds")
        return {"message": f"Attendance model trained successfully: {out}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


@app.post("/train/travel")
def train_travel_model(request: TrainingRequest):
    try:
        out = train_xgb(request.start_year, "TravelTimeSeconds")
        return {"message": f"Travel model trained successfully: {out}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


@app.post("/predict")
async def generate_predictions(request: PredictionRequest):
    """Unified prediction endpoint - generates predictions and optionally stores them"""
    try:
        if request.target not in ["AttendanceTimeSeconds", "TravelTimeSeconds"]:
            raise HTTPException(status_code=400, detail="Target must be 'AttendanceTimeSeconds' or 'TravelTimeSeconds'")
        
        # Use PredictionEngine for consistent, robust prediction generation
        engine = PredictionEngine()
        
        if request.store_results:
            # Generate predictions and store in database (like old bulk endpoint)
            results = engine.generate_and_store_predictions(
                start_year=request.start_year,
                target=request.target,
                max_predictions=request.max_predictions
            )
            
            return {
                "status": "success",
                "predictions_generated": results['data_info']['total_predictions'],
                "predictions_stored": results['data_info']['stored_predictions'],
                "model": f"{results['model_info']['name']} v{results['model_info']['version']}",
                "performance": {
                    "mae_seconds": round(results['metrics']['mae'], 2),
                    "mae_minutes": round(results['metrics']['mae']/60, 2),
                    "rmse_seconds": round(results['metrics']['rmse'], 2),
                    "mape_percentage": round(results['metrics']['mape'], 2)
                },
                "storage_info": results['storage_info']
            }
        else:
            # Generate predictions without storing (for quick testing)
            results = engine.generate_predictions(
                start_year=request.start_year,
                target=request.target,
                max_predictions=request.max_predictions
            )
            
            return {
                "status": "success", 
                "predictions_generated": results['data_info']['total_predictions'],
                "model": f"{results['model_info']['name']} v{results['model_info']['version']}",
                "performance": {
                    "mae_seconds": round(results['metrics']['mae'], 2),
                    "mae_minutes": round(results['metrics']['mae']/60, 2),
                    "rmse_seconds": round(results['metrics']['rmse'], 2),
                    "mape_percentage": round(results['metrics']['mape'], 2)
                },
                "note": "Results not stored in database (store_results=false)"
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction generation failed: {str(e)}")

@app.get("/predictions")
async def get_latest_predictions(limit: int = 100):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        query = """
        SELECT prediction_timestamp, model_name, model_version, 
               predicted_time, actual_time, absolute_error, percentage_error,
               mae, rmse, mape, top_5_features
        FROM model_predictions 
        ORDER BY prediction_timestamp DESC 
        LIMIT ?
        """
        
        cursor.execute(query, (limit,))
        results = cursor.fetchall()
        
        if results:
            predictions = []
            for row in results:
                try:
                    feature_data = json.loads(row[10]) if row[10] and row[10] != 'None' else []
                except:
                    feature_data = row[10] if row[10] else "No features available"
                    
                predictions.append({
                    "timestamp": row[0],
                    "model": {"name": row[1], "version": row[2]},
                    "prediction": {
                        "value_seconds": row[3],
                        "value_minutes": round(row[3]/60, 2)
                    },
                    "actual": {
                        "value_seconds": row[4],
                        "value_minutes": round(row[4]/60, 2)
                    },
                    "accuracy": {
                        "absolute_error": row[5],
                        "percentage_error": row[6],
                        "accuracy_percentage": f"{100 - abs(row[6]):.1f}%"
                    },
                    "features": feature_data
                })
            
            errors = [p["accuracy"]["absolute_error"] for p in predictions]
            avg_error = sum(errors) / len(errors)
            
            conn.close()
            return {
                "status": "success",
                "count": len(predictions),
                "batch_analysis": {
                    "average_error_seconds": round(avg_error, 2),
                    "average_error_minutes": round(avg_error/60, 2),
                    "best_prediction_error": min(errors),
                    "worst_prediction_error": max(errors)
                },
                "predictions": predictions
            }
        else:
            conn.close()
            return {"status": "success", "count": 0, "predictions": [], "message": "No predictions found"}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve predictions: {str(e)}")

@app.get("/metrics")
async def get_metrics_summary():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        batch_query = """
        SELECT mae, rmse, mape, prediction_timestamp, model_name, model_version
        FROM model_predictions 
        ORDER BY prediction_timestamp DESC 
        LIMIT 1
        """
        
        individual_query = """
        SELECT predicted_time, actual_time, absolute_error, percentage_error, prediction_timestamp
        FROM model_predictions 
        ORDER BY prediction_timestamp DESC 
        LIMIT 1
        """
        
        cursor.execute(batch_query)
        batch_result = cursor.fetchone()
        
        cursor.execute(individual_query)
        individual_result = cursor.fetchone()
        
        conn.close()
        
        if batch_result and individual_result:
            most_recent_prediction = {
                "predicted_seconds": individual_result[0],
                "actual_seconds": individual_result[1],
                "absolute_error": individual_result[2],
                "percentage_error": individual_result[3],
                "timestamp": individual_result[4]
            }
            
            summary = {
                "batch_metrics": {
                    "mae_seconds": batch_result[0],
                    "rmse_seconds": batch_result[1],
                    "mape_percentage": batch_result[2],
                    "mae_minutes": round(batch_result[0]/60, 2),
                    "rmse_minutes": round(batch_result[1]/60, 2)
                },
                "model_info": {
                    "name": batch_result[4],
                    "version": batch_result[5],
                    "last_prediction": batch_result[3]
                },
                "recent_prediction_analysis": {
                    "predicted_minutes": round(most_recent_prediction["predicted_seconds"]/60, 2),
                    "actual_minutes": round(most_recent_prediction["actual_seconds"]/60, 2),
                    "error_minutes": round(most_recent_prediction["absolute_error"]/60, 2),
                    "recent_prediction_accuracy": f"{100 - abs(most_recent_prediction['percentage_error']):.1f}%",
                    "recent_error_seconds": f"{most_recent_prediction['absolute_error']:.2f}s",
                    "model_performance_trend": "Latest individual prediction vs batch average"
                }
            }
            return {"status": "success", "data": summary}
        else:
            return {"status": "error", "message": "No predictions found"}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get metrics summary: {str(e)}")


@app.get("/health")
async def get_system_health():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM model_predictions")
        total_count = cursor.fetchone()[0]
        
        cursor.execute("""
            SELECT COUNT(*) FROM model_predictions 
            WHERE datetime(prediction_timestamp) > datetime('now', '-1 day')
        """)
        recent_count = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "status": "healthy",
            "total_predictions": total_count,
            "recent_predictions_24h": recent_count,
            "database_accessible": True
        }
        
    except Exception as e:
        return {
            "status": "unhealthy", 
            "error": str(e),
            "database_accessible": False
        }


@app.get("/models/info")
async def get_model_info():
    try:
        client = MlflowClient()
        models = []
        
        for target in ["AttendanceTimeSeconds", "TravelTimeSeconds"]:
            model_name = f"FirePredictionModel_{target}"
            try:
                latest_version = client.get_latest_versions(model_name, stages=["Production", "Staging"])
                if not latest_version:
                    latest_version = client.get_latest_versions(model_name, stages=["None"])
                
                if latest_version:
                    models.append({
                        "name": model_name,
                        "target": target,
                        "version": latest_version[0].version,
                        "stage": latest_version[0].current_stage,
                        "status": "available"
                    })
            except:
                models.append({
                    "name": model_name,
                    "target": target,
                    "status": "not_found"
                })
        
        return {"models": models}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")