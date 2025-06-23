# Imports librairies
import mlflow
import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix
import implicit
from implicit.evaluation import train_test_split
from workarounds import precision_at_k, mean_average_precision_at_k
import pickle
import os
import random

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(FILE_DIR, ".."))

# Set tracking experiment
mlflow.set_tracking_uri("http://127.0.0.1:8080")

# Define experiment name, run name and artifact_path name
experiment = mlflow.set_experiment("cf_implicit")
run_name = "run_2"
artifact_path = "movies_cf_als"

# Import Dataset
ds_path = os.path.join(PROJECT_DIR, "data/raw/")
ds_name = "ml-latest-small"
df_ratings = pd.read_csv(os.path.join(ds_path, ds_name, "ratings.csv"))

# Transform Data
user_map = {u: i for i, u in enumerate(df_ratings['userId'].unique())}
movie_map = {m: i for i, m in enumerate(df_ratings['movieId'].unique())}
rows = df_ratings['userId'].map(user_map)
cols = df_ratings['movieId'].map(movie_map)

# Parameter search space
param_space = {
    "factors": [10, 20, 30, 40, 50],
    "regularization": [0.01, 0.033, 0.1, 0.33, 1.0],
    "iterations": [10, 15, 30],
    "alpha": [5, 10, 15, 30]
}

def sample_param_set():
    return {
        "factors": random.choice(param_space["factors"]),
        "regularization": random.choice(param_space["regularization"]),
        "iterations": random.choice(param_space["iterations"]),
        "alpha": random.choice(param_space["alpha"]),
        "random_state": 42
    }

# Try 30 random configs
for i in range(30):
    params = sample_param_set()
    alpha = params["alpha"]

    print(f"Trying {params}")

    # Convert ratings to confidence scores
    ratings = df_ratings['rating']
    confidence = 1 + alpha * ratings
    sparse_matrix = coo_matrix((confidence, (rows, cols)))

    # Train/test split
    train, test = train_test_split(sparse_matrix, train_percentage=0.8, random_state=42)

    # Train model
    model = implicit.als.AlternatingLeastSquares(
        factors=params["factors"],
        regularization=params["regularization"],
        iterations=params["iterations"],
        random_state=params["random_state"]
    )
    model.fit(train)

    # Evaluate model
    precision = precision_at_k(model, train, test, K=10)
    mapk = mean_average_precision_at_k(model, train, test, K=10)
    metrics = {"PrecisionTop10": precision, "MAPTop10": mapk}
    print(metrics)

    # Log to MLflow
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        models_path = os.path.join(PROJECT_DIR, "data/models")
        os.makedirs(models_path, exist_ok=True)
        model_file = os.path.join(models_path, "als_model.pkl")

        with open(model_file, "wb") as f:
            pickle.dump(model, f)

        mlflow.log_artifact(model_file, artifact_path=artifact_path)
