import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import ast

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.data.db_utils import get_engine
from src.models.experiment_tfidf_gridsearch import get_best_model_and_params

def train_tfidf():
    engine = get_engine()
    query = """
    SELECT m.movieid, m.title, STRING_AGG(g.name, ' ') AS genres
    FROM movies m
    JOIN moviegenres mg ON m.movieid = mg.movieid
    JOIN genres g ON mg.genreid = g.genreid
    GROUP BY m.movieid, m.title
    """
    df = pd.read_sql(query, con=engine)

    # Get best params or fallback
    model_name = "TfidfRecommender"
    _, best_params = get_best_model_and_params(model_name=model_name, metric_name="precision_at_10")

    # Cast values back to correct types
    params = {
        "ngram_range": ast.literal_eval(best_params["ngram_range"]),
        "min_df": int(best_params["min_df"]),
        "max_df": float(best_params["max_df"]),
        "use_idf": bool(best_params["use_idf"]),
        "smooth_idf" : bool(best_params["smooth_idf"]),
        "sublinear_tf": bool(best_params["sublinear_tf"]),
        "norm": best_params["norm"]
    }

    print(f"Retraining TF-IDF model with best params: {params}")

    vectorizer = TfidfVectorizer(**params)
    tfidf = vectorizer.fit_transform(df["genres"])

    bundle = {
        "movie_ids": df["movieid"].tolist(),
        "titles": df["title"].tolist(),
        "tfidf": tfidf,
        "vectorizer": vectorizer
    }

    models_path = Path(__file__).resolve().parents[2] / "models"
    models_path.mkdir(exist_ok=True)
    with open(models_path / "tfidf_model_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print(f"✅ TF-IDF (CBF) model trained on {len(df)} movies. Saved to tfidf_model_bundle.pkl.")

if __name__ == "__main__":
    train_tfidf()
