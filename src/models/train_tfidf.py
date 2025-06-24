import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine
from src.models.experiment_tfidf_gridsearch import get_best_tfidf_run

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

    params = {
        'ngram_range': (1, 2), 
        'min_df': 1, 
        'max_df': 0.8
    }
    
    # # get best parameters from grid search
    # best_params, run_id = get_best_tfidf_run()
    # # Convert stringified values back to Python types
    # import ast
    # params = {
    #     "ngram_range": ast.literal_eval(params["ngram_range"]),
    #     "min_df": int(params["min_df"]),
    #     "max_df": float(params["max_df"])
    # }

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

    print(f"TF-IDF (CBF) model trained on {len(df)} movies. Saved to tfidf_model_bundle.pkl.")

if __name__ == "__main__":
    train_tfidf()
