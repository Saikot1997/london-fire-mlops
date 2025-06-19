from pathlib import Path
import sys

# Use relative imports for submodules within a package structure
from data.data_setup import load_data
from model.build_user_profile import build_user_profile
from model.unrated_movies_by_user_profile import identify_unrated_movies
from model.recommend_by_genre_similarity import recommend_by_genre_similarity


def run_content_recommender(data_dir: Path, user_id: int):
    """
    Run the full content-based recommendation pipeline for a given user.
    Steps:
    1. Preprocess and save data (if not already done).
    2. Build and save the user's normalized profile.
    3. Identify and save unrated movies for the user.
    4. Compute and return movie recommendations (movieId and similarity).
    """
    # Step 1: Preprocess data
    load_data(data_dir)
    # Step 2: Build user profile
    build_user_profile(data_dir, user_id)
    # Step 3: Identify unrated movies
    identify_unrated_movies(data_dir, user_id)
    # Step 4: Recommend movies by genre similarity
    recommendations_df = recommend_by_genre_similarity(data_dir, user_id)
    # Return as list of tuples (movieId, similarity_score)
    return list(recommendations_df[['movieId', 'similarity_score']].itertuples(index=False, name=None))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.content_recommender <user_id>")
        sys.exit(1)
    user_id = int(sys.argv[1])
    base_dir = Path(__file__).resolve().parent.parent  # src/
    data_dir = base_dir.joinpath('data')
    recommendations = run_content_recommender(data_dir, user_id)
    print("movieId, similarity_score")
    # Sort recommendations by similarity_score in descending order and print top 10
    for movieId, sim in sorted(recommendations, key=lambda x: x[1], reverse=True)[:10]:
        print(f"{movieId}, {sim:.4f}")
