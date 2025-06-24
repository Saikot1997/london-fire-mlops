import pickle
from typing import List

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import linear_kernel

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine
from src.models.train_tfidf import train_tfidf


def recommend_tfidf(user_id: int, n_movies: int = 5) -> List[int]:
    models_path = Path(__file__).resolve().parents[2] / "models"
    model_file = models_path / "tfidf_model_bundle.pkl"

    if not model_file.exists():
        train_tfidf()

    with open(model_file, "rb") as f:
        bundle = pickle.load(f)

    movie_ids = np.array(bundle["movie_ids"])
    titles = np.array(bundle["titles"])
    tfidf = bundle["tfidf"]

    engine = get_engine()
    df = pd.read_sql(
        "SELECT movieid FROM ratings WHERE userid = %s",
        con=engine, params=(user_id,)
    )

    watched_ids = df["movieid"].to_numpy()
    watched_mask = np.isin(movie_ids, watched_ids)
    if not watched_mask.any():
        print(f"No ratings found for user {user_id}")
        return []

    profile_vector = tfidf[watched_mask].mean(axis=0)
    cosine_sim = linear_kernel(np.asarray(profile_vector), tfidf).flatten()

    cosine_sim[watched_mask] = -1  # Exclude already watched
    top_idx = np.argsort(-cosine_sim)[:n_movies]

    recommended_ids = movie_ids[top_idx].astype(int)
    recommended_titles = titles[top_idx]
    scores = cosine_sim[top_idx]

    # print(f"\nTop {n_movies} content-based recommendations for user {user_id}:")
    # for mid, title, score in zip(recommended_ids, recommended_titles, scores):
    #     print(f"{title} (MovieId {mid}) — Score: {score:.4f}")

    return recommended_ids.tolist()

if __name__ == "__main__":
    recommend_tfidf(10003, n_movies=5)
