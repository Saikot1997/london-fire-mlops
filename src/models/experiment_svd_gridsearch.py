import os
from pathlib import Path
import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import GridSearchCV
from surprise.model_selection import train_test_split
from collections import defaultdict
import mlflow
from mlflow import MlflowClient
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine
from dotenv import load_dotenv
import pickle
from itertools import product
from datetime import datetime
import requests
from tempfile import TemporaryDirectory

# Load environment variables
load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:8085")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def precision_at_k(predictions, k=10, threshold=3.5):
    """Precision@K: relevant = prediction ≥ threshold"""
    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, est))

    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_n[uid] = user_ratings[:k]

    precisions = []
    for user_ratings in top_n.values():
        n_rel = sum((est >= threshold) for (_, est) in user_ratings)
        precisions.append(n_rel / k)

    return sum(precisions) / len(precisions)

def mean_average_precision_at_k(predictions, k=10, threshold=3.5):
    """MAP@K for Surprise predictions"""
    from collections import defaultdict

    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, true_r, est))

    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[2], reverse=True)
        top_n[uid] = user_ratings[:k]

    mapk_scores = []

    for user_ratings in top_n.values():
        hits, sum_prec = 0, 0.0
        for i, (_, true_r, _) in enumerate(user_ratings):
            if true_r >= threshold:
                hits += 1
                sum_prec += hits / (i + 1)
        if hits > 0:
            mapk_scores.append(sum_prec / hits)
        else:
            mapk_scores.append(0.0)

    return sum(mapk_scores) / len(mapk_scores) if mapk_scores else 0.0


def fetch_ratings():
    engine = get_engine()
    df = pd.read_sql("SELECT userid, movieid, rating FROM ratings", con=engine)
    df["userid"] = df["userid"].astype(str)
    df["movieid"] = df["movieid"].astype(str)
    return df


# def run_grid_search():
    
#     print("Fetching data...")
#     df = fetch_ratings()
#     reader = Reader(rating_scale=(0.5, 5.0))
#     data = Dataset.load_from_df(df[["userid", "movieid", "rating"]], reader)
    

#     # Define hyperparameter search space
#     param_grid = {
#         'n_factors': [50, 100],
#         'n_epochs': [20, 30, 50],
#         'lr_all': [0.001, 0.005, 0.01],
#         'reg_all': [0.005, 0.02, 0.05],
#         'random_state': [42],
#     }

#     print("Starting grid search...")
#     gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=5, joblib_verbose=2, refit=True)
#     gs.fit(data)

#     print("\n=== Best RMSE Score ===")
#     print(gs.best_score["rmse"])
#     best_params = gs.best_params["rmse"]
#     print("Best parameters:", best_params)
    

#     # Optionally save best model
#     best_model = gs.best_estimator["rmse"]
     
#     # # Step: Create fresh train/test split for evaluation
#     trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
#     best_model.fit(trainset)
#     predictions = best_model.test(testset)

#     precision = precision_at_k(predictions, k=10)
#     mapk = mean_average_precision_at_k(predictions, k=10)

#     print("\n=== Custom Top-K Metrics ===")
#     print(f"Precision@10: {precision:.4f}")
#     print(f"MAP@10:       {mapk:.4f}")
    
#     # train best model on full dataset
#     trainset = data.build_full_trainset()
#     best_model.fit(trainset)
    
#     bundle = {
#         "model": best_model,
#         "best_params": gs.best_params["rmse"],
#         "best_score": gs.best_score["rmse"],
#         "trainset": trainset,
#     }

#     models_path = Path(__file__).resolve().parents[2] / "models"
#     models_path.mkdir(exist_ok=True)
#     with open(models_path / "svd_model_bundle.pkl", "wb") as f:
#         import pickle
#         pickle.dump(bundle, f)

#     print("Best model retrained and saved to 'models/svd_model_bundle.pkl'.")


# def get_best_svd_params(
#     experiment_name="SVD_Grid_Search_Experiment",
#     fallback_params=None,
#     timeout_seconds=5
# ):
#     if fallback_params is None:
#         fallback_params = {
#             "n_factors": 100,
#             "n_epochs": 30,
#             "lr_all": 0.01,
#             "reg_all": 0.05,
#             "random_state": 42
#         }

#     try:
#         # Quick check: is the server up?
#         mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
#         ping_url = mlflow.get_tracking_uri().rstrip("/") + "/api/2.0/mlflow/experiments/list"
#         requests.get(ping_url, timeout=timeout_seconds)

#         client = MlflowClient()
#         experiment = client.get_experiment_by_name(experiment_name)
#         if experiment is None:
#             print(f"⚠️ No experiment named '{experiment_name}' found. Using fallback parameters.")
#             return fallback_params

#         runs = client.search_runs(
#             experiment_ids=[experiment.experiment_id],
#             order_by=["metrics.rmse ASC"],
#             max_results=1
#         )

#         if not runs:
#             print(f"⚠️ No successful runs found in experiment '{experiment_name}'. Using fallback.")
#             return fallback_params

#         best_run = runs[0]
#         params = best_run.data.params

#         return {
#             "n_factors": int(params["n_factors"]),
#             "n_epochs": int(params["n_epochs"]),
#             "lr_all": float(params["lr_all"]),
#             "reg_all": float(params["reg_all"]),
#             "random_state": int(params.get("random_state", 42))
#         }

#     except Exception as e:
#         print(f"⚠️ MLflow unreachable or failed. Using fallback parameters. Reason: {e}")
#         return fallback_params


def get_best_model_and_params(
    model_name="SurpriseSVD",
    metric_name="rmse",
    fallback_params=None,
    timeout_seconds=5
) -> tuple:
    if fallback_params is None:
        fallback_params = {
            "n_factors": 100,
            "n_epochs": 30,
            "lr_all": 0.01,
            "reg_all": 0.05,
            "random_state": 42
        }

    try:
        # Check if MLflow tracking server is reachable
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        ping_url = mlflow.get_tracking_uri().rstrip("/") + "/api/2.0/mlflow/experiments/list"
        requests.get(ping_url, timeout=timeout_seconds)

        client = MlflowClient()
        versions = client.search_model_versions(f"name='{model_name}'")

        best_version = None
        best_metric = None
        best_params = None

        for v in versions:
            run = client.get_run(v.run_id)
            metric = run.data.metrics.get(metric_name)
            if metric is not None:
                if (best_metric is None) or (metric < best_metric):
                    best_metric = metric
                    best_version = v
                    best_params = cast_params(run.data.params)

        if best_version is not None:
            return best_version, best_params
        else:
            print(f"⚠️ No model version with metric '{metric_name}' found. Using fallback.")
            return None, cast_params(fallback_params)

    except Exception as e:
        print(f"⚠️ MLflow unreachable or error occurred. Using fallback parameters. Reason: {e}")
        return None, cast_params(fallback_params)
    

def ensure_valid_experiment(base_name: str) -> str:
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(base_name)

    if experiment is None:
        return base_name if client.create_experiment(base_name) else base_name

    if experiment.lifecycle_stage == "deleted":
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_name = f"{base_name}_{timestamp}"
        print(f"⚠️ Experiment '{base_name}' is deleted. Creating new experiment: {new_name}")
        client.create_experiment(new_name)
        return new_name

    return base_name


def get_model_savepath(experiment_id, run_id):
    return Path(str(Path(__file__).resolve().parents[2])) / "mlruns" / experiment_id / run_id / "artifacts" / "svd_model.pkl"


class SurpriseSVDWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        with open(context.artifacts["svd_model"], "rb") as f:
            self.model = pickle.load(f)
    
    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return np.array([
            self.model.predict(row["user"], row["item"]).est
            for _, row in model_input.iterrows()
        ])
        

def register_best_model(best_model, best_params, best_rmse, experiment_name="SVD_Grid_Search_Experiment"):
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="best_model") as run:
        mlflow.log_params(best_params)
        mlflow.log_metric("rmse", best_rmse)
        models_path = Path(__file__).resolve().parents[2] / "models"
        models_path.mkdir(exist_ok=True)
        model_file = models_path / "svd_best_model.pkl"
        with open(model_file, "wb") as f:
            pickle.dump(best_model, f)
            
        
        # Log as a pyfunc model
        mlflow.pyfunc.log_model(
            name="model",
            python_model=SurpriseSVDWrapper(),
            artifacts={"svd_model": str(model_file)}
        )
        model_uri = f"runs:/{run.info.run_id}/model"
        mlflow.register_model(model_uri, "SurpriseSVD", tags={"best_model": "true"})
        print(f"✅ Registered best model (RMSE={best_rmse:.4f}) as 'SurpriseSVD'")
        

def get_latest_rmse(model_name):
    client = MlflowClient()
    # Fetch all versions, sorted by version number descending
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        return None  # No previous model registered
    # Get latest version (highest version number)
    latest = max(versions, key=lambda v: int(v.version))
    # Fetch run metrics
    run = client.get_run(latest.run_id)
    return run.data.metrics.get("rmse")

def register_best_model_if_better(best_model, best_params, best_rmse, experiment_name="SVD_Grid_Search_Experiment", model_name="SurpriseSVD"):
    mlflow.set_experiment(experiment_name)
    previous_rmse = get_latest_rmse(model_name)
    print(f"Previous best RMSE: {previous_rmse}")
    print(f"New model RMSE: {best_rmse}")
    # If no previous model or new model is better, register it
    if previous_rmse is None or best_rmse < previous_rmse:
        with mlflow.start_run(run_name="best_model") as run:
            mlflow.log_params(best_params)
            mlflow.log_metric("rmse", best_rmse)
            
            model_savedir = Path(f"mlruns/{run.info.experiment_id}/{run.info.run_id}/artifacts/model")
            os.makedirs(model_savedir, exist_ok=True)
            model_savepath = model_savedir / "model.pkl"
            with open(model_savepath, "wb") as f:
                pickle.dump(best_model, f)
            print("Saved model to " + str(model_savepath))
            
            # Save and log as pyfunc model (see previous answer)
            # class SurpriseSVDWrapper(mlflow.pyfunc.PythonModel):
            #     def load_context(self, context) -> None:
            #         with open(context.artifacts["svd_model"], "rb") as f:
            #             self.model = pickle.load(f)
            #     def predict(self, context, model_input):
            #         return [self.model.predict(row["user"], row["item"]).est for _, row in model_input.iterrows()]
            models_path = Path(__file__).resolve().parents[2] / "models"
            models_path.mkdir(exist_ok=True)
            model_file = models_path / "svd_best_model.pkl"
            with open(model_file, "wb") as f:
                pickle.dump(best_model, f)
            input_example = fetch_ratings().head().rename(columns={"userid": "user", "movieid": "item"})

            mlflow.pyfunc.log_model(
                name="model",
                python_model=SurpriseSVDWrapper(),
                artifacts={"svd_model": str(model_file)},
                input_example=input_example[["user", "item"]]
            )
            model_uri = f"runs:/{run.info.run_id}/model"
            mlflow.register_model(model_uri, model_name)
            print(f"✅ Registered new best model (RMSE={best_rmse:.4f}) as '{model_name}'")
    else:
        print("🚫 New model is not better. Registration skipped.")
        
def cast_params(params: dict) -> dict:
    return {
        "n_factors": int(params["n_factors"]),
        "n_epochs": int(params["n_epochs"]),
        "lr_all": float(params["lr_all"]),
        "reg_all": float(params["reg_all"]),
        "random_state": int(params.get("random_state", 42)),
    }


def run_grid_search_with_mlflow():
    
    MODEL_NAME = "SurpriseSVD"
    EXPERIMENT_NAME = "SVD_Grid_Search_Experiment"
    
    # Set up MLflow tracking
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    # Handle experiment creation/deletion
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if not experiment:
        client.create_experiment(EXPERIMENT_NAME)
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    # Alternatively, ensure valid experiment with a timestamp at the end of each run:
    # replace the previous block with:
    # experiment = ensure_valid_experiment(EXPERIMENT_NAME)
    
    
    print("Fetching data...")
    df = fetch_ratings()
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[["userid", "movieid", "rating"]], reader)

    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    # param_grid = {
    #     'n_factors': [50, 100, 150],
    #     'n_epochs': [20, 30, 50],
    #     'lr_all': [0.001, 0.005, 0.01],
    #     'reg_all': [0.005, 0.02, 0.05, 0.1],
    #     'random_state': [42],
    # }
    
    # edit parameters for grid search here, EDIT HERE, edit params here
    param_grid = {
        'n_factors': [125, 150, 175],
        'n_epochs': [50],
        'lr_all': [0.01],
        'reg_all': [0.1],
        'random_state': [42],
    }

    best_rmse = float('inf')
    best_model = None
    best_params = None
    best_run_info = None

    for n_factors, n_epochs, lr_all, reg_all, random_state in product(
        param_grid['n_factors'],
        param_grid['n_epochs'],
        param_grid['lr_all'],
        param_grid['reg_all'],
        param_grid['random_state']
    ):
        with mlflow.start_run() as run:
            mlflow.log_params({
                "n_factors": n_factors,
                "n_epochs": n_epochs,
                "lr_all": lr_all,
                "reg_all": reg_all,
                "random_state": random_state
            })

            model = SVD(
                n_factors=n_factors,
                n_epochs=n_epochs,
                lr_all=lr_all,
                reg_all=reg_all,
                random_state=random_state
            )
            model.fit(trainset)
            predictions = model.test(testset)

            rmse = accuracy.rmse(predictions, verbose=False)
            mae = accuracy.mae(predictions, verbose=False)
            prec = precision_at_k(predictions, k=10)
            mapk = mean_average_precision_at_k(predictions, k=10)

            mlflow.log_metrics({
                "rmse": rmse,
                "mae": mae,
                "precision_at_10": prec,
                "map_at_10": mapk
            })
            

            # model_savepath = get_model_savepath(run.info.experiment_id, run.info.run_id)
            
            # # Create a persistent artifact path inside the shared volume
            # artifact_dir = Path("mlruns/tmp_artifacts")
            # artifact_dir.mkdir(parents=True, exist_ok=True)
            # model_savepath = Path(artifact_dir) / "svd_model.pkl"
            # with open(model_savepath, "wb") as f:
            #     pickle.dump(model, f)
            # mlflow.log_artifact(str(model_savepath), artifact_path="models")
        
            # with TemporaryDirectory() as tmpdir:
            #     model_savepath = Path(tmpdir) / "svd_model.pkl"
            #     with open(model_savepath, "wb") as f:
            #         pickle.dump(model, f)
            #     print(str(model_savepath))
            #     mlflow.log_artifact(str(model_savepath), artifact_path="model")
            
            # model_savedir = Path("mlruns/tmp")
            # os.makedirs(model_savedir, exist_ok=True)
            # model_savepath = model_savedir / "svd_model.pkl"
            # with open(model_savepath, "wb") as f:
            #     pickle.dump(model, f)
            # print(str(model_savepath))
            # mlflow.log_artifact(str(model_savedir), artifact_path="model")
            
            model_savedir = Path(f"mlruns/{run.info.experiment_id}/{run.info.run_id}/artifacts/model")
            os.makedirs(model_savedir, exist_ok=True)
            model_savepath = model_savedir / "svd_model.pkl"
            with open(model_savepath, "wb") as f:
                pickle.dump(model, f)
            print("Saved model to " + str(model_savepath))
            
            

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_params = {
                    "n_factors": n_factors,
                    "n_epochs": n_epochs,
                    "lr_all": lr_all,
                    "reg_all": reg_all
                }
                best_run_info = run.info
                

    if best_model:
        full_trainset = data.build_full_trainset()
        best_model.fit(full_trainset)

        bundle = {
            "model": best_model,
            "trainset": full_trainset,
            "best_params": best_params,
            "best_score": best_rmse
        }

        models_path = Path(__file__).resolve().parents[2] / "models"
        models_path.mkdir(exist_ok=True)
        model_file = models_path / "svd_model_bundle.pkl"

        with open(model_file, "wb") as f:
            pickle.dump(bundle, f)

        print(f"Best model saved with RMSE={best_rmse:.4f} to {model_file}")
        
        # register_best_model(best_model, best_params, best_rmse, experiment_name=EXPERIMENT_NAME)
        register_best_model_if_better(best_model, best_params, best_rmse, experiment_name=EXPERIMENT_NAME, model_name=MODEL_NAME)
        # # Register and promote model
        # if best_run_info is not None:
        #     # register_and_promote_model(best_run_info)
        #     # Get model URI
        #     model_uri, run_id = get_model_uri(MLFLOW_TRACKING_URI, EXPERIMENT_NAME, best_run_info.run_id)

        #     # Register model with initial tags
        #     model_details = register_model(model_uri, "Best_SVD_Model", "best_svd_model")


def main():
    """
    Main function to run the grid search and register the best model.
    """
    print("Starting SVD Grid Search with MLflow...")
    run_grid_search_with_mlflow()
    print(get_best_model_and_params())
    print("Grid search completed.")
    

if __name__ == "__main__":
    main()
