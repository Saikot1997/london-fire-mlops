import os
import sys
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from itertools import product
from collections import defaultdict
from dotenv import load_dotenv
import mlflow
from mlflow import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import requests
import random

# Setup
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine

# Load environment variables
load_dotenv()
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:8085")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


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


def ndcg_at_k(recommended, relevant, k=10):
    dcg = 0.0
    for i, rec in enumerate(recommended[:k]):
        if rec in relevant:
            dcg += 1 / np.log2(i + 2)
    ideal_dcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def average_precision_at_k(top_k, relevant, k=10):
    hits, sum_precisions = 0, 0.0
    for i, rec in enumerate(top_k[:k]):
        if rec in relevant:
            hits += 1
            sum_precisions += hits / (i + 1)
    return sum_precisions / min(len(relevant), k) if relevant else 0.0

def recall_at_k(top_k, relevant, k=10):
    if not relevant:
        return 0.0
    return len(set(top_k) & set(relevant)) / len(relevant)

def evaluate_user_profile_metrics(tfidf, movie_ids, ratings_df, k=10, threshold=3.5):
    movie_id_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}
    precisions, recalls, ndcgs, maps = [], [], [], []

    user_ratings = ratings_df.groupby("userid")[["movieid", "rating"]].apply(
        lambda df: list(zip(df["movieid"], df["rating"]))
    ).to_dict()

    for user, rated_items in user_ratings.items():
        # Only consider users with at least 2 liked items
        liked_items = [mid for mid, r in rated_items if r >= threshold and mid in movie_id_to_idx]
        if len(liked_items) < 2:
            continue

        # Randomly select one liked item as test, use the rest for profile
        test_item = random.choice(liked_items)
        train_liked_items = [movie_id_to_idx[mid] for mid in liked_items if mid != test_item]

        # Build user profile
        user_profile = np.asarray(tfidf[train_liked_items].mean(axis=0))

        # Exclude all items the user has rated from recommendations
        rated_set = set(mid for mid, _ in rated_items)
        scores = cosine_similarity(user_profile, tfidf).flatten()
        scored_movies = [
            (movie_ids[i], score)
            for i, score in enumerate(scores)
            if movie_ids[i] not in rated_set
        ]
        scored_movies.sort(key=lambda x: x[1], reverse=True)
        top_k = [mid for mid, _ in scored_movies[:k]]

        relevant = {test_item}
        precisions.append(len(set(top_k) & relevant) / k)
        recalls.append(recall_at_k(top_k, relevant, k=k))
        ndcgs.append(ndcg_at_k(top_k, relevant, k=k))
        maps.append(average_precision_at_k(top_k, relevant, k=k))

    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    avg_ndcg = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
    avg_map = sum(maps) / len(maps) if maps else 0.0
    return avg_precision, avg_recall, avg_ndcg, avg_map


class TfidfModelWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        with open(context.artifacts["tfidf_model"], "rb") as f:
            self.bundle = pickle.load(f)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        tfidf = self.bundle["tfidf"]
        movie_ids = self.bundle["movie_ids"]

        movie_id_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}
        all_scores = []

        for _, row in model_input.iterrows():
            liked = row["liked_movies"]
            liked_idxs = [movie_id_to_idx[mid] for mid in liked if mid in movie_id_to_idx]
            if not liked_idxs:
                all_scores.append([])
                continue
            profile = np.asarray(tfidf[liked_idxs].mean(axis=0))
            scores = cosine_similarity(profile, tfidf).flatten()
            top_k = sorted([(movie_ids[i], score) for i, score in enumerate(scores)], key=lambda x: x[1], reverse=True)[:10]
            all_scores.append(top_k)

        return all_scores


def get_latest_precision(model_name):
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        return None
    latest = max(versions, key=lambda v: int(v.version))
    run = client.get_run(latest.run_id)
    return run.data.metrics.get("precision_at_10")


def register_best_model_if_better(bundle, params, score, experiment_name, model_name):
    mlflow.set_experiment(experiment_name)
    previous_score = get_latest_precision(model_name)
    print(f"Previous best Precision@10: {previous_score}")
    print(f"New model Precision@10: {score}")

    if previous_score is None or score > previous_score:
        with mlflow.start_run(run_name="best_model") as run:
            mlflow.log_params(params)
            mlflow.log_metric("precision_at_10", score)

            models_path = Path(__file__).resolve().parents[2] / "models"
            models_path.mkdir(exist_ok=True)
            model_file = models_path / "tfidf_best_model.pkl"
            with open(model_file, "wb") as f:
                pickle.dump(bundle, f)

            example_input = pd.DataFrame({
                "user_id": ["1"],
                "liked_movies": [["1", "2"]]
            })

            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=TfidfModelWrapper(),
                artifacts={"tfidf_model": str(model_file)},
                input_example=example_input
            )

            model_uri = f"runs:/{run.info.run_id}/model"
            mlflow.register_model(model_uri, model_name)
            print(f"✅ Registered new best model as '{model_name}'")


def get_best_model_and_params(model_name="TfidfRecommender", metric_name="precision_at_10", fallback_params=None, timeout_seconds=5):
    if fallback_params is None:
        fallback_params = {
            "ngram_range": "(1, 1)",
            "min_df": 2,
            "max_df": 0.9,
            "use_idf": True,
            "smooth_idf" : True,
            "sublinear_tf": False,
            "norm": 'l2'
        }

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        ping_url = mlflow.get_tracking_uri().rstrip("/") + "/api/2.0/mlflow/experiments/list"
        requests.get(ping_url, timeout=timeout_seconds)

        client = MlflowClient()
        versions = client.search_model_versions(f"name='{model_name}'")

        best_version, best_metric, best_params = None, None, None

        for v in versions:
            run = client.get_run(v.run_id)
            metric = run.data.metrics.get(metric_name)
            if metric is not None and (best_metric is None or metric > best_metric):
                best_metric = metric
                best_version = v
                best_params = run.data.params

        return (best_version, best_params) if best_version else (None, fallback_params)
    except Exception as e:
        print(f"⚠️ MLflow unreachable or failed. Using fallback. Reason: {e}")
        return None, fallback_params


def run_tfidf_grid_search_with_mlflow():
    MODEL_NAME = "TfidfRecommender"
    EXPERIMENT_NAME = "TFIDF_Fast_Grid_Search"

    movie_df = fetch_movie_genres()
    ratings_df = fetch_ratings()

    param_grid = {
        "ngram_range": [(1, 1), (1, 2)],
        "min_df": [1, 2, 3],
        "max_df": [0.75, 0.9, 1.0],
        "use_idf": [True],
        "smooth_idf": [True, False],
        "sublinear_tf": [False, True],
        "norm": ["l2", None]
    }
    
    param_grid = {
        "ngram_range": [(1, 1), (1, 2)],
        "min_df": [1],
        "max_df": [0.9],
        "use_idf": [True],
        "smooth_idf": [True],
        "sublinear_tf": [False],
        "norm": ["l2"]
    }
    
    param_grid = {
        "ngram_range": [(1, 2)],
        "min_df": [1],
        "max_df": [0.9],
        "use_idf": [True],
        "smooth_idf": [True],
        "sublinear_tf": [True],
        "norm": ["l2"]
    }

    best_score = -1
    best_bundle = None
    best_params = None

    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT_NAME)
    mlflow.set_experiment(EXPERIMENT_NAME)

    for ngram_range, min_df, max_df, use_idf, smooth_idf, sublinear_tf, norm in product(
        param_grid["ngram_range"],
        param_grid["min_df"],
        param_grid["max_df"],
        param_grid["use_idf"],
        param_grid["smooth_idf"],
        param_grid["sublinear_tf"],
        param_grid["norm"]
    ):
        with mlflow.start_run(experiment_id=experiment_id) as run:
            params = {
                "ngram_range": str(ngram_range),
                "min_df": min_df,
                "max_df": max_df,
                "use_idf": use_idf,
                "smooth_idf": smooth_idf,
                "sublinear_tf": sublinear_tf,
                "norm": norm
            }
            mlflow.log_params(params)

            vectorizer = TfidfVectorizer(
                ngram_range=ngram_range,
                min_df=min_df,
                max_df=max_df,
                use_idf=use_idf,
                smooth_idf=smooth_idf,
                sublinear_tf=sublinear_tf,
                norm=norm
            )
            tfidf = vectorizer.fit_transform(movie_df["genres"])
            movie_ids = movie_df["movieid"].tolist()

            precision, recall, ndcg, mapk = evaluate_user_profile_metrics(tfidf, movie_ids, ratings_df, k=10, threshold=3.5)
            mlflow.log_metric("precision_at_10", precision)
            mlflow.log_metric("recall_at_10", recall)
            mlflow.log_metric("ndcg_at_10", ndcg)
            mlflow.log_metric("map_at_10", mapk)

            bundle = {
                "movie_ids": movie_ids,
                "titles": movie_df["title"].tolist(),
                "tfidf": tfidf,
                "vectorizer": vectorizer
            }

            model_savedir = Path(f"mlruns/{run.info.experiment_id}/{run.info.run_id}/artifacts/model")
            model_savedir.mkdir(parents=True, exist_ok=True)
            model_file = model_savedir / "tfidf_model.pkl"
            with open(model_file, "wb") as f:
                pickle.dump(bundle, f)
            print(f"Saved model to {model_file}")

            if precision > best_score:
                best_score = precision
                best_bundle = bundle
                best_params = params

    if best_bundle:
        models_path = Path(__file__).resolve().parents[2] / "models"
        models_path.mkdir(exist_ok=True)
        final_model_path = models_path / "tfidf_model_bundle.pkl"
        with open(final_model_path, "wb") as f:
            pickle.dump(best_bundle, f)
        print(f"✅ Best model saved to {final_model_path} with Precision@10 = {best_score:.4f}")

        register_best_model_if_better(best_bundle, best_params, best_score, EXPERIMENT_NAME, MODEL_NAME)


def main():
    print("🚀 Starting fast TF-IDF grid search with user-profile evaluation...")
    run_tfidf_grid_search_with_mlflow()
    print("✅ Finished TF-IDF grid search.")


if __name__ == "__main__":
    main()
