import os
import pickle
import pandas as pd
from surprise import SVD, Dataset, Reader

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db import get_engine
from src.models.experiment_svd_gridsearch import get_best_svd_params, get_best_model_and_params



def train_svd():
    engine = get_engine()
    df = pd.read_sql("SELECT userid, movieid, rating FROM ratings", con=engine)
    df["userid"] = df["userid"].astype(str)
    df["movieid"] = df["movieid"].astype(str)

    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[["userid", "movieid", "rating"]], reader)
    trainset = data.build_full_trainset()
    
    # params = {'n_factors': 100, 'n_epochs': 20, 'lr_all': 0.005, 'reg_all': 0.02}
    # params = {'n_factors': 100, 'n_epochs': 30, 'lr_all': 0.01, 'reg_all': 0.05}
    # Get best parameters (or default)
    # params = get_best_svd_params()
    model, params = get_best_model_and_params("SurpriseSVD", metric_name="rmse")
    print(f"Retraining SVD with best params: {params}")
    model = SVD(**params, biased=True)
    model.fit(trainset)

    project_dir = Path(__file__).resolve().parents[2]
    models_path = os.path.join(project_dir, "models")
    os.makedirs(models_path, exist_ok=True)

    bundle = {
        "model": model,
        "trainset": trainset,
    }

    with open(os.path.join(models_path, "svd_model_bundle.pkl"), "wb") as f:
        pickle.dump(bundle, f)

if __name__ == "__main__":
    train_svd()
