# train_hybrid.py

from src.models.train_svd import train_svd
from src.models.train_tfidf import train_tfidf

def train_hybrid():
    """
    Train the hybrid recommender system by training both SVD (collaborative filter) and TF-IDF (content based filter) models.
    """
    train_svd()
    train_tfidf()
    
if __name__ == "__main__":
    train_hybrid()
    print("Hybrid recommender system trained successfully.")