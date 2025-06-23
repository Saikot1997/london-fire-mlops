import os
import pickle
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sklearn.feature_extraction.text import TfidfVectorizer

load_dotenv()

DB = dict(
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432)),
)

def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{DB['user']}:{DB['password']}@{DB['host']}:{DB['port']}/{DB['dbname']}"
    )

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

    # Create a TF-IDF matrix from genres text
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(df["genres"])

    bundle = {
        "movie_ids": df["movieid"].tolist(),
        "titles": df["title"].tolist(),
        "tfidf": tfidf,
        "vectorizer": vectorizer
    }

    models_path = Path(__file__).resolve().parents[2] / "models"
    models_path.mkdir(exist_ok=True)
    with open(models_path / "cbf_model_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print(f"CBF model trained on {len(df)} movies. Saved to cbf_model_bundle.pkl.")

if __name__ == "__main__":
    train_tfidf()
