import os
import pickle
from pathlib import Path
import sys
from typing import List

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from surprise import KNNWithMeans, Trainset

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

def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}"
    )

def get_user_ratings_from_db(user_id, engine):
    query = """
        SELECT movieId, rating
        FROM ratings
        WHERE userId = %s
    """
    return pd.read_sql(query, engine, params=(user_id,))

def recommend_knn(user_id=42, n_movies=5) -> List[int]:
    project_dir = Path(__file__).resolve().parents[2]
    models_path = os.path.join(project_dir, "models")
    model_file = os.path.join(models_path, "knn_model_bundle.pkl")
    if not os.path.exists(model_file):
        train_als()

    with open(model_file, "rb") as f:
        bundle = pickle.load(f)

    model: KNNWithMeans = bundle["model"]
    trainset: Trainset = bundle["trainset"]

    if str(user_id) not in trainset._raw2inner_id_users:
        return []

    inner_uid = trainset.to_inner_uid(str(user_id))
    rated_iids = set(j for (j, _) in trainset.ur[inner_uid])

    # Predict ratings for all unseen movies
    predictions = []
    for iid in trainset.all_items():
        if iid in rated_iids:
            continue
        raw_iid = trainset.to_raw_iid(iid)
        pred = model.predict(str(user_id), raw_iid)
        predictions.append((raw_iid, pred.est))

    # Sort predictions by estimated rating
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_predictions = predictions[:n_movies]

    # Load movie titles
    engine = get_engine()
    movie_ids = tuple(int(mid) for mid, _ in top_predictions)
    movie_df = pd.read_sql(
        f"SELECT movieid, title FROM movies WHERE movieid IN {movie_ids}",
        con=engine
    ).set_index("movieid")

    # Display recommendations
    print(f"Top {len(top_predictions)} recommendations for user {user_id}:")
    for movie_id, est_rating in top_predictions:
        movie_id_int = int(movie_id)
        title = movie_df.loc[movie_id_int, "title"] if movie_id_int in movie_df.index else "Unknown"
        print(f"{title} (Movie ID: {movie_id_int}) — Estimated Rating: {est_rating:.2f}")

    return [int(mid) for mid, _ in top_predictions]


if __name__ == "__main__":
    recommended_movie_ids = recommend_knn()
    print("Recommended movieIds:", recommended_movie_ids)
