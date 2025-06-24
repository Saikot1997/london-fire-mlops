import os
import pickle

import pandas as pd
from surprise import Dataset, Reader, KNNWithMeans, Trainset
from surprise.model_selection import train_test_split

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine
from src.models.workarounds import precision_at_k, mean_average_precision_at_k


def train_knn():
    # Load ratings from DB
    engine = get_engine()
    df_ratings = pd.read_sql("SELECT userid, movieid, rating FROM ratings", con=engine)

    # Surprise requires user/item IDs to be strings
    df_ratings['userid'] = df_ratings['userid'].astype(str)
    df_ratings['movieid'] = df_ratings['movieid'].astype(str)

    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df_ratings[['userid', 'movieid', 'rating']], reader)

    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    algo = KNNWithMeans(k=40, sim_options={'name': 'msd', 'min_support': 3, 'user_based': True})
    algo.fit(trainset)

    # Reverse maps (needed for display or recommendations)
    user_map = {uid: i for i, uid in enumerate(trainset._raw2inner_id_users.keys())}
    movie_map = {iid: i for i, iid in enumerate(trainset._raw2inner_id_items.keys())}
    reverse_user_map = {v: k for k, v in user_map.items()}
    reverse_movie_map = {v: k for k, v in movie_map.items()}

    # Save model bundle
    project_dir = Path(__file__).resolve().parents[2]
    models_path = os.path.join(project_dir, "models")
    os.makedirs(models_path, exist_ok=True)

    bundle = {
        "model": algo,
        "trainset": trainset,
        "user_map": user_map,
        "movie_map": movie_map,
        "reverse_user_map": reverse_user_map,
        "reverse_movie_map": reverse_movie_map,
    }

    with open(os.path.join(models_path, "knn_model_bundle.pkl"), "wb") as f:
        pickle.dump(bundle, f)

    # Optional: Evaluate model
    # preds = algo.test(testset)
    # precision = precision_at_k(preds, k=10)
    # mapk = mean_average_precision_at_k(preds, k=10)
    # print({"Precision@10": precision, "MAP@10": mapk})

if __name__ == "__main__":
    train_knn()
