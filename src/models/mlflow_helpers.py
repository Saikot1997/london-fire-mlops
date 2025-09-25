import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
import os
from mlflow import pyfunc
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.misc.helper_functions import prepare_time_series_data
from mlflow.models.signature import infer_signature
import logging
logging.getLogger("mlflow").setLevel(logging.WARNING)

EXPERIMENT_NAME = "LondonFire_BestModel"

def log_and_register_xgb_model(model, X_test, y_test, TARGET, feature_importance_df):
    """
    Logs XGBoost model, metrics, feature importance, and registers best version.
    """
    mlflow.set_experiment(EXPERIMENT_NAME)
    model_name = f"FirePredictionModel_{TARGET}"

    with mlflow.start_run(run_name=f"XGB_{TARGET}") as run:
        # Log model
        input_example = X_test.head(1)
        y_pred = model.predict(X_test)
        signature = infer_signature(X_test, y_pred)
        mlflow.xgboost.log_model(
            model, 
            name="model", 
            registered_model_name=model_name,
            signature=signature,
            input_example=input_example
)

        # Predict & metrics
        # y_pred = model.predict(X_test)
        # Convert to numpy arrays to avoid pandas Series issues
        if hasattr(y_test, 'values'):
            y_test = y_test.values
        if hasattr(y_pred, 'values'):
            y_pred = y_pred.values

        mae = float(np.mean(np.abs(y_test - y_pred)))
        rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))
        r2 = float(1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2))

        mlflow.log_metrics({"MAE": mae, "RMSE": rmse, "R2": r2})

        # Feature importance
        fi_path = f"models/feature_importance_{TARGET}.csv"
        os.makedirs("models", exist_ok=True)
        feature_importance_df.to_csv(fi_path, index=False)
        mlflow.log_artifact(fi_path)

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "run_id": run.info.run_id}


class EnsembleModel(pyfunc.PythonModel):
    def __init__(self, xgb_model, sarimax_model, sarimax_features, xgb_weight=0.6):
        self.xgb_model = xgb_model
        self.sarimax_model = sarimax_model
        self.sarimax_features = sarimax_features
        self.xgb_weight = xgb_weight

    def predict(self, context, model_input):
        # Ensure model_input is clean
        if isinstance(model_input, pd.DataFrame):
            # Clean any NaN/inf values that might cause SARIMAX issues
            model_input_clean = model_input.copy()
            for col in self.sarimax_features:
                if col in model_input_clean.columns:
                    model_input_clean[col] = model_input_clean[col].fillna(method='ffill').fillna(0)
                    model_input_clean[col] = model_input_clean[col].replace([np.inf, -np.inf], 0)
        
        # XGB predictions
        xgb_input = model_input_clean.drop(columns=['DateOfCall_dt'], errors='ignore')
        xgb_preds = self.xgb_model.predict(xgb_input)

        # SARIMAX predictions
        exog_data = model_input_clean[self.sarimax_features]
        sarimax_preds = self.sarimax_model.forecast(steps=len(model_input_clean), exog=exog_data)
        
        # Return numpy array to avoid pandas issues
        ensemble_result = (self.xgb_weight * xgb_preds) + ((1 - self.xgb_weight) * sarimax_preds)
        return np.asarray(ensemble_result)

def log_and_register_ensemble_model(xgb_model, sarimax_model, sarimax_features, X_test, y_test, TARGET, xgb_weight=0.6):
    """
    Logs ensemble model to MLflow and registers production if best.
    """
    import os
    import sys
    import subprocess
    import pickle
    import tempfile
    import numpy as np
    
    mlflow.set_experiment(EXPERIMENT_NAME)
    model_name = f"FirePredictionModel_{TARGET}"
    os.makedirs("models", exist_ok=True)

    # Always create the ensemble object
    ensemble = EnsembleModel(xgb_model, sarimax_model, sarimax_features, xgb_weight=xgb_weight)
    
    # Prepare input example
    input_example = X_test.head(1).copy()
    input_example = input_example.drop(columns=['DateOfCall_dt'], errors='ignore')
    
    # Get predictions for metrics
    if os.environ.get('AIRFLOW_CTX_DAG_ID'):
        print("Running in Airflow - getting ensemble predictions via subprocess")
        
        # Get XGB predictions directly
        X_test_no_date = X_test.drop(columns=['DateOfCall_dt'], errors='ignore')
        xgb_pred = xgb_model.predict(X_test_no_date)
        
        # Get SARIMAX predictions via subprocess
        temp_file = tempfile.mktemp(suffix='.pkl')
        
        # Ensure X_test has the right features for SARIMAX
        X_test_for_sarimax = X_test[sarimax_features] if all(f in X_test.columns for f in sarimax_features) else X_test_no_date[sarimax_features]
        
        with open(temp_file, 'wb') as f:
            pickle.dump((sarimax_model, X_test_for_sarimax), f)
        
        code = f"""
import pickle
import warnings
warnings.filterwarnings('ignore')

with open('{temp_file}', 'rb') as f:
    sarimax_model, X_exog = pickle.load(f)

try:
    # SARIMAX forecast needs the exogenous variables
    sarimax_pred = sarimax_model.forecast(steps=len(X_exog), exog=X_exog)
    
    # Convert to array
    if hasattr(sarimax_pred, 'values'):
        sarimax_pred = sarimax_pred.values
    
    with open('{temp_file}.out', 'wb') as f:
        pickle.dump(sarimax_pred, f)
except Exception as e:
    print(f"Error: {{e}}")
    import sys
    sys.exit(1)
"""
        
        try:
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0 and os.path.exists(f'{temp_file}.out'):
                with open(f'{temp_file}.out', 'rb') as f:
                    sarimax_pred = pickle.load(f)
                # Real ensemble predictions
                y_pred_array = (xgb_weight * xgb_pred) + ((1 - xgb_weight) * sarimax_pred)
                print("Got full ensemble predictions")
            else:
                print(f"SARIMAX subprocess failed: {result.stderr}")
                print("Using XGB only for metrics")
                y_pred_array = xgb_pred
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)
            if os.path.exists(f'{temp_file}.out'):
                os.unlink(f'{temp_file}.out')
            
    else:
        # Full ensemble predictions locally
        X_test_ts, y_test_ts = prepare_time_series_data(X_test, y_test)
        y_pred = ensemble.predict(None, X_test_ts)
        y_pred_array = np.asarray(y_pred).flatten()
    
    # Calculate real metrics
    if hasattr(y_test, 'values'):
        y_test_array = y_test.values.flatten()
    else:
        y_test_array = np.asarray(y_test).flatten()
        
    min_length = min(len(y_test_array), len(y_pred_array))
    y_test_array = y_test_array[:min_length]
    y_pred_array = y_pred_array[:min_length]
    
    mae = float(np.mean(np.abs(y_test_array - y_pred_array)))
    rmse = float(np.sqrt(np.mean((y_test_array - y_pred_array) ** 2)))
    r2 = float(1 - np.sum((y_test_array - y_pred_array) ** 2) / np.sum((y_test_array - np.mean(y_test_array)) ** 2))
    
    print(f"Ensemble Metrics - MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.4f}")
    
    # Log to MLflow
    with mlflow.start_run(run_name=f"Ensemble_{TARGET}") as run:
        mlflow.log_metrics({"MAE": mae, "RMSE": rmse, "R2": r2})
        
        if os.environ.get('AIRFLOW_CTX_DAG_ID'):
            # Skip signature validation in Airflow
            mlflow.pyfunc.log_model(
                name="model", 
                python_model=ensemble,
                registered_model_name=model_name
            )
        else:
            from mlflow.models.signature import infer_signature
            signature = infer_signature(input_example, y_pred_array[:1])
            mlflow.pyfunc.log_model(
                name="model", 
                python_model=ensemble,
                registered_model_name=model_name,
                signature=signature,
                input_example=input_example
            )
    
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "run_id": run.info.run_id}


def register_best_model(metrics_xgb, metrics_ensemble, TARGET, weights=None):
    """
    Decide which model (XGB vs Ensemble) is better using multiple metrics
    and update production only if it's better than current prod.
    """
    if weights is None:
        weights = {"RMSE": 0.5, "MAE": 0.3, "R2": 0.2}

    client = MlflowClient()
    model_name = f"FirePredictionModel_{TARGET}"

    # Compute scores (higher is better)
    def score(metrics):
        return (
            weights["RMSE"] * (-metrics["RMSE"]) +
            weights["MAE"] * (-metrics["MAE"]) +
            weights["R2"] * metrics["R2"]
        )

    score_xgb = score(metrics_xgb)
    score_ensemble = score(metrics_ensemble)

    # Pick candidate
    candidate = metrics_ensemble if score_ensemble > score_xgb else metrics_xgb
    candidate_run_id = candidate["run_id"]
    candidate_score = score(candidate)

    # Check current production
    try:
        prod_version = client.get_model_version_by_alias(model_name, "production")
        prod_run_id = prod_version.run_id
        prod_metrics = mlflow.get_run(prod_run_id).data.metrics
        prod_metrics = {
            "RMSE": prod_metrics.get("RMSE", np.inf),
            "MAE": prod_metrics.get("MAE", np.inf),
            "R2": prod_metrics.get("R2", -np.inf)
        }
        prod_score = score(prod_metrics)
    except Exception:
        prod_version = None
        prod_score = -np.inf

    # Compare & decide
    if candidate_score > prod_score:
        model_uri = f"runs:/{candidate_run_id}/model"
        result = mlflow.register_model(model_uri=model_uri, name=model_name)
        client.set_registered_model_alias(name=model_name, alias="production", version=result.version)
        print(f"✅ Updated production to version {result.version} (Score={candidate_score:.4f})")
        return result.version
    else:
        print(f"⚠️ Candidate worse (Score={candidate_score:.4f} vs prod {prod_score:.4f}). Keeping current production.")
        return prod_version.version if prod_version else None


def log_ensemble_metrics(y_test_dict, predictions_dict, targets):
    """
    Logs metrics for multiple targets in an ensemble to MLflow.

    Parameters:
        y_test_dict (dict): dictionary of y_test for each target
        predictions_dict (dict): dictionary of predictions for each target
        targets (list): list of target names
    """
    mlflow.set_experiment(EXPERIMENT_NAME)
    all_metrics = {}

    for target in targets:
        y_test = y_test_dict[target]
        y_pred = predictions_dict[target]

        y_test = np.asarray(y_test).flatten()
        y_pred = np.asarray(y_pred).flatten()

        # Ensure lengths match
        if len(y_test) != len(y_pred):
            min_len = min(len(y_test), len(y_pred))
            y_test = y_test[:min_len]
            y_pred = y_pred[:min_len]

        # Calculate metrics with explicit numpy operations
        mae = np.mean(np.abs(y_test - y_pred)).astype(float).item()
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2)).astype(float).item()
        r2 = (1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)).astype(float).item()

        all_metrics[target] = {"MAE": mae, "RMSE": rmse, "R2": r2}

        # Log to MLflow
        with mlflow.start_run(run_name=f"Ensemble_{target}"):
            mlflow.log_metrics({"MAE": mae, "RMSE": rmse, "R2": r2})

        print(f"✅ Logged metrics for {target}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")

    return all_metrics
