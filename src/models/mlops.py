import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
import os
from mlflow import pyfunc
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.misc.helper_functions import prepare_time_series_data

EXPERIMENT_NAME = "LondonFire_BestModel"

def log_and_register_xgb_model(model, X_test, y_test, TARGET, feature_importance_df):
    """
    Logs XGBoost model, metrics, feature importance, and registers best version.
    """
    mlflow.set_experiment(EXPERIMENT_NAME)
    model_name = f"FirePredictionModel_{TARGET}"

    with mlflow.start_run(run_name=f"XGB_{TARGET}") as run:
        # Log model
        mlflow.xgboost.log_model(model, artifact_path="model", registered_model_name=model_name)

        # Predict & metrics
        y_pred = model.predict(X_test)
        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)

        mlflow.log_metrics({"MAE": mae, "RMSE": rmse, "R2": r2})

        # Feature importance
        fi_path = f"models/feature_importance_{TARGET}.csv"
        os.makedirs("models", exist_ok=True)
        feature_importance_df.to_csv(fi_path, index=False)
        mlflow.log_artifact(fi_path)

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "run_id": run.info.run_id}


class EnsembleModel(pyfunc.PythonModel):
    """
    Ensemble wrapper: XGB + SARIMAX
    """
    def __init__(self, xgb_model, sarimax_model, sarimax_features, xgb_weight=0.6):
        self.xgb_model = xgb_model
        self.sarimax_model = sarimax_model
        self.sarimax_features = sarimax_features
        self.xgb_weight = xgb_weight

    def predict(self, context, model_input):
        # XGB predictions
        xgb_input = model_input.drop(columns=['DateOfCall_dt'], errors='ignore')
        xgb_preds = self.xgb_model.predict(xgb_input)

        # SARIMAX predictions
        sarimax_preds = self.sarimax_model.forecast(
            steps=len(model_input),
            exog=model_input[self.sarimax_features]
        )

        # Weighted ensemble
        return (self.xgb_weight * xgb_preds) + ((1 - self.xgb_weight) * sarimax_preds)


def log_and_register_ensemble_model(xgb_model, sarimax_model, sarimax_features, X_test, y_test, TARGET, xgb_weight=0.6):
    """
    Logs ensemble model to MLflow and registers production if best.
    """
    mlflow.set_experiment(EXPERIMENT_NAME)
    model_name = f"FirePredictionModel_{TARGET}"
    os.makedirs("models", exist_ok=True)

    ensemble = EnsembleModel(xgb_model, sarimax_model, sarimax_features, xgb_weight=xgb_weight)

    with mlflow.start_run(run_name=f"Ensemble_{TARGET}") as run:
        # Log ensemble as pyfunc
        mlflow.pyfunc.log_model(artifact_path="model", python_model=ensemble, registered_model_name=model_name)

        # Predictions & metrics
        y_pred = ensemble.predict(None, X_test)
        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)

        mlflow.log_metrics({"MAE": mae, "RMSE": rmse, "R2": r2})

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "run_id": run.info.run_id, "ensemble_model": ensemble}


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

        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)

        all_metrics[target] = {"MAE": mae, "RMSE": rmse, "R2": r2}

        # Log to MLflow
        with mlflow.start_run(run_name=f"Ensemble_{target}"):
            mlflow.log_metrics({"MAE": mae, "RMSE": rmse, "R2": r2})

        print(f"✅ Logged metrics for {target}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")

    return all_metrics
