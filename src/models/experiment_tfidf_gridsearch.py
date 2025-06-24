import os
import sys
import pickle
import pandas as pd
from pathlib import Path
from itertools import product

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import mlflow
from dotenv import load_dotenv
from datetime import datetime

# Load project root
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine

# Load environment variables
load_dotenv()
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:8085")


def fetch_movie_genres():
    engine = get_engine()
    query = """
    SELECT m.movieid, m.title, STRING_AGG(g.name, ' ') AS genres
    FROM movies m
    JOIN moviegenres mg ON m.movieid = mg.movieid
    JOIN genres g ON mg.genreid = g.genreid
    GROUP BY m.movieid, m.title
    """
    df = pd.read_sql(query, con=engine)
    df["movieid"] = df["movieid"].astype(str)
    return df


def fetch_ratings():
    engine = get_engine()
    df = pd.read_sql("SELECT userid, movieid, rating FROM ratings", con=engine)
    df["userid"] = df["userid"].astype(str)
    df["movieid"] = df["movieid"].astype(str)
    return df


def precision_at_k(similarity_matrix, movie_ids, ratings_df, k=10, threshold=3.5):
    from collections import defaultdict

    user_likes = (
        ratings_df[ratings_df["rating"] >= threshold]
        .groupby("userid")["movieid"]
        .apply(set)
        .to_dict()
    )

    movie_id_to_idx = {str(mid): idx for idx, mid in enumerate(movie_ids)}
    idx_to_movie_id = {idx: str(mid) for idx, mid in enumerate(movie_ids)}

    precisions = []
    for user, liked_movies in user_likes.items():
        liked_movies = list(liked_movies)
        if not liked_movies:
            continue

        relevant_recs = 0
        total_recs = 0
        seen = set()

        for liked_mid in liked_movies:
            if liked_mid not in movie_id_to_idx:
                continue
            idx = movie_id_to_idx[liked_mid]
            scores = list(enumerate(similarity_matrix[idx]))
            scores = sorted(scores, key=lambda x: x[1], reverse=True)
            top = [
                idx_to_movie_id[i]
                for i, _ in scores
                if idx_to_movie_id[i] != liked_mid and idx_to_movie_id[i] not in seen
            ][:k]
            seen.update(top)

            hits = len(set(top) & set(liked_movies))
            relevant_recs += hits
            total_recs += k

        if total_recs > 0:
            precisions.append(relevant_recs / total_recs)

    return sum(precisions) / len(precisions) if precisions else 0.0


def ensure_valid_experiment(experiment_name):
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        return client.create_experiment(experiment_name)

    if experiment.lifecycle_stage == "deleted":
        new_name = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"⚠️ Experiment '{experiment_name}' is deleted. Creating new experiment: {new_name}")
        return client.create_experiment(new_name)

    return experiment.experiment_id


def get_best_tfidf_run(experiment_name: str = "TFIDF_Grid_Search_Experiment"):
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' does not exist.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.precision_at_10 DESC"],
        max_results=1
    )

    if not runs:
        raise ValueError("No successful runs found.")

    best_run = runs[0]
    return best_run.data.params, best_run.info.run_id


def run_tfidf_grid_search():
    print("Fetching movie genres...")
    movie_df = fetch_movie_genres()
    print("Fetched movie genres.")
    print("Fetching ratings...")
    ratings_df = fetch_ratings()
    print("Fetched ratings.")

    param_grid = {
        "ngram_range": [(1, 1), (1, 2)],
        "min_df": [1, 2, 5],
        "max_df": [0.75, 0.9, 1.0]
    }

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment_name = "TFIDF_Grid_Search_Experiment"
    # experiment_id = ensure_valid_experiment(experiment_name)
    mlflow.set_experiment(experiment_name=experiment_name)

    best_score = -1
    best_bundle = None

    for ngram_range, min_df, max_df in product(
        param_grid["ngram_range"],
        param_grid["min_df"],
        param_grid["max_df"],
    ):
        with mlflow.start_run() as run:
            mlflow.log_params({
                "ngram_range": str(ngram_range),
                "min_df": min_df,
                "max_df": max_df
            })

            vectorizer = TfidfVectorizer(
                ngram_range=ngram_range,
                min_df=min_df,
                max_df=max_df
            )
            tfidf = vectorizer.fit_transform(movie_df["genres"])
            similarity_matrix = linear_kernel(tfidf, tfidf)

            score = precision_at_k(
                similarity_matrix,
                movie_df["movieid"].tolist(),
                ratings_df,
                k=10,
                threshold=3.5
            )
            mlflow.log_metric("precision_at_10", score)

            bundle = {
                "movie_ids": movie_df["movieid"].tolist(),
                "titles": movie_df["title"].tolist(),
                "tfidf": tfidf,
                "vectorizer": vectorizer
            }

            models_path = Path(__file__).resolve().parents[2] / "models"
            models_path.mkdir(exist_ok=True)
            model_file = models_path / f"tfidf_model_bundle_{run.info.run_id}.pkl"
            with open(model_file, "wb") as f:
                pickle.dump(bundle, f)

            mlflow.log_artifact(str(model_file), artifact_path="models")

            if score > best_score:
                best_score = score
                best_bundle = bundle

    if best_bundle:
        final_model_path = Path(__file__).resolve().parents[2] / "models" / "tfidf_model_bundle.pkl"
        with open(final_model_path, "wb") as f:
            pickle.dump(best_bundle, f)
        print(f"✅ Best TF-IDF model saved to: {final_model_path} (Precision@10 = {best_score:.4f})")


if __name__ == "__main__":
    run_tfidf_grid_search()
