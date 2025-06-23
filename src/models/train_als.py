# Imports librairies
import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix
import implicit
from implicit.evaluation import train_test_split
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
# from implicit.evaluation import precision_at_k, mean_average_precision_at_k
from src.models.workarounds import precision_at_k, mean_average_precision_at_k
import pickle
from pathlib import Path
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
from threadpoolctl import threadpool_limits
threadpool_limits(1, "blas")

load_dotenv()

DB_CONFIG = dict(
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432))
)

def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}"
    )

def train_als():
    # Import Database
    project_dir = Path(__file__).resolve().parents[2]
    # dataset_path = f"{project_dir}/data/raw/"
    # dataset_name = "ml-latest-small"
    engine = get_engine()
    df_ratings = pd.read_sql("SELECT userid as userid, movieid as movieid, rating FROM ratings", con=engine)
    # df_ratings


    # Transform Data
    user_map = {u: i for i, u in enumerate(df_ratings['userid'].unique())}
    movie_map = {m: i for i, m in enumerate(df_ratings['movieid'].unique())}
    
    alpha = 1  # Tunable hyperparameter
    rows = df_ratings['userid'].map(user_map)
    cols = df_ratings['movieid'].map(movie_map)
    ratings = df_ratings['rating']
    # Convert ratings to confidence scores
    confidence = alpha * ratings # + 1

    sparse_matrix = coo_matrix((confidence, (rows, cols)))
    matrix_csr = sparse_matrix.tocsr()

    # Train model
    # train, test = train_test_split(sparse_matrix, train_percentage=0.8)
    params = {
        "factors": 64,  # Number of latent factors
        "regularization": 0.05,  # Regularization term
        "iterations": 15,  # Number of iterations
    }
    model = implicit.als.AlternatingLeastSquares(**params)
    model.fit(matrix_csr)

    models_path = os.path.join(project_dir, "models")
    os.makedirs(models_path, exist_ok=True)

    # with open(os.path.join(models_path, "cf_als_model.pkl"), "wb") as f:
    #     pickle.dump(model, f)
        
    bundle = {
        "model": model,
        "user_map": user_map,
        "movie_map": movie_map,
        "reverse_user_map": {v: k for k, v in user_map.items()},
        "reverse_movie_map": {v: k for k, v in movie_map.items()},
    }

    with open(os.path.join(models_path, "cf_als_model_bundle.pkl"), "wb") as f:
        pickle.dump(bundle, f)

    # Evaluate model
    # Precision@10
    # precision = precision_at_k(model, train, test, K=10)
    # MAP@10
    # mapk = mean_average_precision_at_k(model, train, test, K=10)

    # metrics = {"Precision@10": precision, "MAP@10": mapk}

    # print(metrics)
    
    
if __name__ == "__main__":
    train_als()