import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

from surprise import SVD, Dataset, Reader
from surprise.model_selection import GridSearchCV
from surprise.model_selection import train_test_split  # Make sure this import is at the top

from collections import defaultdict

def precision_at_k(predictions, k=10, threshold=3.5):
    """Precision@K: relevant = prediction ≥ threshold"""
    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, est))

    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_n[uid] = user_ratings[:k]

    precisions = []
    for user_ratings in top_n.values():
        n_rel = sum((est >= threshold) for (_, est) in user_ratings)
        precisions.append(n_rel / k)

    return sum(precisions) / len(precisions)

def mean_average_precision_at_k(predictions, k=10, threshold=3.5):
    """MAP@K for Surprise predictions"""
    from collections import defaultdict

    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, true_r, est))

    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[2], reverse=True)
        top_n[uid] = user_ratings[:k]

    mapk_scores = []

    for user_ratings in top_n.values():
        hits, sum_prec = 0, 0.0
        for i, (_, true_r, _) in enumerate(user_ratings):
            if true_r >= threshold:
                hits += 1
                sum_prec += hits / (i + 1)
        if hits > 0:
            mapk_scores.append(sum_prec / hits)
        else:
            mapk_scores.append(0.0)

    return sum(mapk_scores) / len(mapk_scores) if mapk_scores else 0.0


# Load environment variables
load_dotenv()

# DB config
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

def fetch_ratings():
    engine = get_engine()
    df = pd.read_sql("SELECT userid, movieid, rating FROM ratings", con=engine)
    df["userid"] = df["userid"].astype(str)
    df["movieid"] = df["movieid"].astype(str)
    return df

def run_grid_search():
    print("Fetching data...")
    df = fetch_ratings()
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[["userid", "movieid", "rating"]], reader)

    # Define hyperparameter search space
    param_grid = {
        'n_factors': [50, 100],
        'n_epochs': [20, 30, 50],
        'lr_all': [0.001, 0.005, 0.01],
        'reg_all': [0.005, 0.02, 0.05]
    }

    print("Starting grid search...")
    gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=5, joblib_verbose=2, refit=True)
    gs.fit(data)

    print("\n=== Best RMSE Score ===")
    print(gs.best_score["rmse"])
    print("Best parameters:", gs.best_params["rmse"])

    # Optionally save best model
    best_model = gs.best_estimator["rmse"]
     
    # # Step: Create fresh train/test split for evaluation
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    best_model.fit(trainset)
    predictions = best_model.test(testset)

    precision = precision_at_k(predictions, k=10)
    mapk = mean_average_precision_at_k(predictions, k=10)

    print("\n=== Custom Top-K Metrics ===")
    print(f"Precision@10: {precision:.4f}")
    print(f"MAP@10:       {mapk:.4f}")
    
    # train best model on full dataset
    trainset = data.build_full_trainset()
    best_model.fit(trainset)
    
    
    bundle = {
        "model": best_model,
        "best_params": gs.best_params["rmse"],
        "best_score": gs.best_score["rmse"],
        "trainset": trainset,
    }

    models_path = Path(__file__).resolve().parents[2] / "models"
    models_path.mkdir(exist_ok=True)
    with open(models_path / "svd_model_bundle.pkl", "wb") as f:
        import pickle
        pickle.dump(bundle, f)

    print("Best model retrained and saved to 'models/svd_model_bundle.pkl'.")

if __name__ == "__main__":
    run_grid_search()
