"""
Prediction engine for MLflow models with database storage.
"""

import pandas as pd
import numpy as np
import sqlite3
import mlflow
import mlflow.xgboost
import json
import os
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Dict, Tuple, Optional, Any


class PredictionEngine:
    """Prediction engine for loading MLflow models and storing results."""
    
    def __init__(self, project_root: str = None):
        if project_root:
            self.project_root = os.path.abspath(project_root)
        else:
            current_file = os.path.abspath(__file__)
            self.project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
        
        self.db_path = os.path.join(self.project_root, 'data', 'sql', 'model_predictions.db')
        
    def get_model_name_for_target(self, target: str) -> str:
        return f"FirePredictionModel_{target}"
        
    def load_latest_model_from_mlflow(self, model_name: str = "FirePredictionModel_AttendanceTimeSeconds") -> Tuple[Any, Optional[str]]:
        """Load the latest registered model from MLflow"""
        try:
            client = mlflow.tracking.MlflowClient()
            latest_version = client.get_latest_versions(model_name, stages=["Production", "Staging"])
            
            if not latest_version:
                latest_version = client.get_latest_versions(model_name, stages=["None"])
            
            if latest_version:
                model_version = latest_version[0].version
                model_uri = f"models:/{model_name}/{model_version}"
                
                try:
                    model = mlflow.xgboost.load_model(model_uri)
                    print(f"Loaded XGBoost model {model_name} version {model_version}")
                except Exception as xgb_error:
                    print(f"XGBoost loading failed: {xgb_error}, trying pyfunc...")
                    try:
                        model = mlflow.pyfunc.load_model(model_uri)
                    except Exception as pyfunc_error:
                        raise Exception(f"Could not load model with any method: XGB error: {xgb_error}, PyFunc error: {pyfunc_error}")
                
                return model, model_version
            else:
                raise Exception(f"No model found with name {model_name}")
                
        except Exception as e:
            return None, None

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        return {
            'mae': float(mae),
            'rmse': float(rmse),
            'mape': float(mape)
        }

    def get_top_features(self) -> list:
        return [
            'TravelTimeSeconds',
            'distance_to_station_km',
            'hour_of_day',
            'incident_severity',
            'resource_availability'
        ]

    def load_test_data(self, start_year: int = 2023, target: str = 'AttendanceTimeSeconds') -> Tuple[pd.DataFrame, pd.Series]:
        try:
            data_path = os.path.abspath(os.path.join(self.project_root, 'data', 'processed'))
            X_test_path = os.path.join(data_path, f'X_test_{start_year}_ATS.csv')
            y_test_path = os.path.join(data_path, f'y_test_{start_year}_ATS.csv')
            
            X_test = pd.read_csv(X_test_path)
            y_test = pd.read_csv(y_test_path)
            
            if len(X_test) > 2000:
                X_test = X_test.head(2000)
                y_test = y_test.head(2000)
            
            if isinstance(y_test, pd.DataFrame):
                y_test = y_test.iloc[:, 0]
                
            # Fix XGBoost data type issue
            if 'DateOfCall_dt' in X_test.columns:
                X_test = X_test.drop('DateOfCall_dt', axis=1)
                
            return X_test, y_test
            
        except Exception as e:
            raise

    def create_database_table(self):
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            conn = sqlite3.connect(self.db_path)
            
            create_table_sql = """
            CREATE TABLE IF NOT EXISTS model_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_timestamp TEXT,
                incident_id INTEGER,
                predicted_time REAL,
                actual_time REAL,
                prediction_error REAL,
                absolute_error REAL,
                percentage_error REAL,
                top_5_features TEXT,
                model_version TEXT,
                model_name TEXT,
                mae REAL,
                rmse REAL,
                mape REAL
            )
            """
            conn.execute(create_table_sql)
            conn.commit()
            conn.close()
            
        except Exception as e:
            print(f"Error creating database table: {e}")
            raise

    def store_predictions(self, predictions_data: list):
        try:
            self.create_database_table()
            
            conn = sqlite3.connect(self.db_path)
            df_predictions = pd.DataFrame(predictions_data)
            df_predictions.to_sql('model_predictions', conn, if_exists='append', index=False)
            conn.commit()
            conn.close()
            
        except Exception as e:
            raise

    def generate_predictions(self, start_year: int = 2023, target: str = 'AttendanceTimeSeconds',
                           model_name: str = None, max_predictions: int = 1000) -> Dict[str, Any]:
        if model_name is None:
            model_name = self.get_model_name_for_target(target)
            
        X_test, y_test = self.load_test_data(start_year, target)
        
        model, model_version = self.load_latest_model_from_mlflow(model_name)
        if model is None:
            raise Exception("Could not load model from MLflow")
        
        try:
            test_sample = X_test.iloc[0:1]
            test_pred = model.predict(test_sample)
        except Exception as e:
            raise Exception(f"Model prediction test failed: {e}")
        
        batch_size = 100
        y_pred_list = []
        
        for i in range(0, len(X_test), batch_size):
            batch_end = min(i + batch_size, len(X_test))
            batch_X = X_test.iloc[i:batch_end]
            
            try:
                batch_pred = model.predict(batch_X)
                y_pred_list.extend(batch_pred)
            except Exception as e:
                raise
        
        y_pred = np.array(y_pred_list)
        
        metrics = self.calculate_metrics(y_test, y_pred)
        top_features = self.get_top_features()
        
        predictions_data = []
        prediction_timestamp = datetime.now()
        
        n_store = min(max_predictions, len(y_pred))
        
        for i in range(n_store):
            feature_values = {}
            for feat in top_features:
                if feat in X_test.columns:
                    feature_values[feat] = float(X_test.iloc[i][feat])
                else:
                    feature_values[feat] = None
            
            prediction_record = {
                'prediction_timestamp': prediction_timestamp,
                'incident_id': i,
                'predicted_time': float(y_pred[i]),
                'actual_time': float(y_test.iloc[i]),
                'prediction_error': float(y_test.iloc[i] - y_pred[i]),
                'absolute_error': float(abs(y_test.iloc[i] - y_pred[i])),
                'percentage_error': float(abs(y_test.iloc[i] - y_pred[i]) / y_test.iloc[i] * 100) if y_test.iloc[i] != 0 else 0,
                'top_5_features': json.dumps(feature_values),
                'model_version': model_version,
                'model_name': model_name,
                'mae': metrics['mae'],
                'rmse': metrics['rmse'],
                'mape': metrics['mape']
            }
            predictions_data.append(prediction_record)
        
        return {
            'metrics': metrics,
            'predictions_data': predictions_data,
            'model_info': {
                'name': model_name,
                'version': model_version
            },
            'data_info': {
                'total_predictions': len(y_pred),
                'stored_predictions': n_store,
                'start_year': start_year,
                'target': target
            }
        }

    def generate_and_store_predictions(self, start_year: int = 2023, target: str = 'AttendanceTimeSeconds',
                                     model_name: str = None, max_predictions: int = 1000) -> Dict[str, Any]:
        results = self.generate_predictions(start_year, target, model_name, max_predictions)
        self.store_predictions(results['predictions_data'])
        
        return {
            'metrics': results['metrics'],
            'model_info': results['model_info'],
            'data_info': results['data_info'],
            'storage_info': {
                'database_path': self.db_path,
                'stored_count': len(results['predictions_data'])
            }
        }


def generate_and_store_predictions(start_year: int = 2023, target: str = 'AttendanceTimeSeconds',
                                 project_root: str = None) -> Dict[str, Any]:
    """Simple function interface for generating and storing predictions"""
    engine = PredictionEngine(project_root)
    return engine.generate_and_store_predictions(start_year, target)
    return engine.generate_and_store_predictions(start_year, target)


if __name__ == "__main__":
    engine = PredictionEngine()
    results = engine.generate_and_store_predictions(start_year=2023, target='AttendanceTimeSeconds')
    
    print("Prediction generation completed!")
    print(f"Metrics: {results['metrics']}")
    print(f"Model: {results['model_info']}")
    print(f"Storage: {results['storage_info']}")