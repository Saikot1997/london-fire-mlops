import pickle
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from dotenv import load_dotenv
from sklearn.metrics.pairwise import linear_kernel
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.models.recommend_svd import get_engine


def get_titles_for_ids(movie_ids):
    engine = get_engine()
    # Prepare the query with placeholders
    placeholders = ','.join(['%s'] * len(movie_ids))
    query = f"SELECT movieid, title FROM movies WHERE movieid IN ({placeholders})"
    # Convert movie_ids to a tuple
    df = pd.read_sql(query, con=engine, params=tuple(movie_ids))
    return dict(zip(df["movieid"].astype(str), df["title"]))


def hybrid_recommend(user_id, n_movies=10, alpha=0.5):
    # Load SVD model
    with open("models/svd_model_bundle.pkl", "rb") as f:
        svd_bundle = pickle.load(f)
    svd_model = svd_bundle["model"]
    trainset = svd_bundle["trainset"]

    # Load CBF model
    with open("models/tfidf_model_bundle.pkl", "rb") as f:
        cbf_bundle = pickle.load(f)
    movie_ids = np.array(cbf_bundle["movie_ids"]).astype(str)
    tfidf = cbf_bundle["tfidf"]

    # Get watched movie IDs for the user
    engine = get_engine()
    df = pd.read_sql(
        "SELECT movieid FROM ratings WHERE userid = %s",
        con=engine, params=(user_id,)
    )
    watched_ids = df["movieid"].astype(str)
    watched_mask = np.isin(movie_ids, watched_ids)

    # Candidate movies: those not yet rated by the user
    candidate_mask = ~np.isin(movie_ids, list(watched_ids))
    candidate_movie_ids = movie_ids[candidate_mask]

    # SVD scores (predicted ratings)
    svd_scores = []
    for movie_id in candidate_movie_ids:
        try:
            pred = svd_model.predict(str(user_id), str(movie_id))
            svd_scores.append(pred.est)
        except Exception:
            svd_scores.append(0)  # Or np.nan, handle as you prefer

    svd_scores = np.array(svd_scores)

    # CBF scores (cosine similarity)
    # watched_mask = np.isin(movie_ids, list(watched_ids))
    if not watched_mask.any():
        print(f"No ratings found for user {user_id}")
        return []

    profile_vector = tfidf[watched_mask].mean(axis=0)
    cosine_sim = linear_kernel(np.asarray(profile_vector), tfidf[candidate_mask]).flatten()

    # Normalize both scores to [0, 1]
    def minmax(x):
        x = np.array(x)
        return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)

    svd_norm = minmax(svd_scores)
    cbf_norm = minmax(cosine_sim)

    # Blend scores
    final_scores = alpha * svd_norm + (1 - alpha) * cbf_norm

    # Get top-N recommendations
    top_idx = np.argsort(-final_scores)[:n_movies]
    recommended_ids = candidate_movie_ids[top_idx]
    recommended_scores = final_scores[top_idx]
    
    # id_to_title = get_titles_for_ids([str(mid) for mid in recommended_ids])
    # for mid, score in zip(recommended_ids, recommended_scores):
    #     title = id_to_title.get(str(mid), "Unknown Title")
    #     print(f"{title} (MovieId {mid}) — Hybrid Score: {score:.4f}")

    return recommended_ids.tolist()

if __name__ == "__main__":
    hybrid_recommend(user_id=10007, n_movies=10, alpha=0.5)