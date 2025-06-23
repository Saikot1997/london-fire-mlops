import numpy as np
from scipy.sparse import csr_matrix
import pickle
from pathlib import Path
import os
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine
import sys
from pathlib import Path
from typing import List
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.models.train_als import train_als

load_dotenv()

DB_CONFIG = dict(
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432))
)

def connect_db():
    dsn = (
        f"dbname={DB_CONFIG['dbname']} "
        f"user={DB_CONFIG['user']} "
        f"password={DB_CONFIG['password']} "
        f"host={DB_CONFIG['host']} "
        f"port={DB_CONFIG['port']}"
    )
    return psycopg2.connect(dsn)

def get_engine():
    return create_engine(f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}")
    
def get_user_ratings_from_db(user_id, engine):
    query = """
        SELECT movieId, rating
        FROM ratings
        WHERE userId = %s
    """
    return pd.read_sql(query, engine, params=(user_id,))


def convert_to_internal(movie_ratings, movie_map):
    return [
        (movie_map[movie_id], rating)
        for movie_id, rating in movie_ratings
        if movie_id in movie_map
    ]
    
    
def create_sparse_user_vector(internal_ratings, num_items):
    row = np.zeros(num_items)
    for item_idx, rating in internal_ratings:
        row[item_idx] = rating
    return csr_matrix(row)


def recommend_als(user_id=43, n_movies=5) -> List[int]:
    # return [i for i in range(1,n_movies+1)]
    project_dir = Path(__file__).resolve().parents[2]
    models_path = os.path.join(project_dir, "models")
    model_file = os.path.join(models_path, "cf_als_model_bundle.pkl")
    if not os.path.exists(model_file):
        train_als()
    
    with open(model_file, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    user_map = bundle["user_map"]
    movie_map = bundle["movie_map"]
    reverse_user_map = bundle["reverse_user_map"]
    reverse_movie_map = bundle["reverse_movie_map"]

    # with connect_db() as conn:
    engine = get_engine()
    df = get_user_ratings_from_db(user_id, engine)

    movie_ratings = list(df.itertuples(index=False, name=None))  # → [(296, 4.0), (318, 5.0), ...]

    internal_ratings = convert_to_internal(movie_ratings, movie_map)
    user_vector = create_sparse_user_vector(internal_ratings, num_items=model.item_factors.shape[0])

    if user_id not in user_map:
        # train_als()
        return []  # or fallback to popularity-based recommendations

    internal_user_id = user_map[user_id]

    recommendations = model.recommend(
        userid=internal_user_id,
        user_items=user_vector,
        N=n_movies,
        filter_already_liked_items=True
    )

    # recommendations = model.recommend(userid=user_id, user_items=user_vector, N=n_movies, filter_already_liked_items=True)
    # print(recommendations)
    # Map back to movieIds
    # reverse_movie_map = {v: k for k, v in movie_map.items()}
    # recommended_movie_ids = [reverse_movie_map[i] for i, _ in recommendations]
    recommended_movie_ids = [int(reverse_movie_map[i]) for i in recommendations[0]]
    # recommended_movie_ids = [int(reverse_movie_map[i]) for i, _ in recommendations]
    # print(recommendations)

    # print("Recommended movieIds:", recommended_movie_ids)
    
    return recommended_movie_ids
    
    
if __name__ == "__main__":
    recommended_movie_ids = recommend_als()
    print("Recommended movieIds:", recommended_movie_ids)