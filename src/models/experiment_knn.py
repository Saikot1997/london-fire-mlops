import os
from surprise import Dataset, Reader, KNNWithMeans
from surprise.model_selection import GridSearchCV
import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine

def fetch_ratings():
    engine = get_engine()
    query = "SELECT userid, movieid, rating FROM ratings"
    df = pd.read_sql(query, con=engine)
    df["userid"] = df["userid"].astype(str)
    df["movieid"] = df["movieid"].astype(str)
    return df

def run_grid_search():
    df = fetch_ratings()
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[["userid", "movieid", "rating"]], reader)

    param_grid = {
        "k": [20, 30, 40],
        "sim_options": {
            "name": ["cosine", "msd"],
            "min_support": [3, 5],
            "user_based": [True, False]
        }
    }

    gs = GridSearchCV(KNNWithMeans, param_grid, measures=["rmse", "mae"], cv=3, joblib_verbose=2)
    gs.fit(data)

    print("Best RMSE:", gs.best_score["rmse"])
    print("Best params:", gs.best_params["rmse"])

if __name__ == "__main__":
    run_grid_search()
