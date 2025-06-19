from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from sklearn.preprocessing import Normalizer


def recommend_by_genre_similarity(data_dir: Path, user_id: int) -> pd.DataFrame:
    """
    Recommend unrated movies for a user by computing cosine similarity between the user's genre profile
    and the genre vectors of unrated movies.

    This function loads preprocessed genres and user profile data, normalizes the genre vectors
    for unrated movies, and computes the cosine similarity between the user's normalized profile and each
    unrated movie. The resulting similarity scores are saved to a CSV and returned as a DataFrame.

    Parameters
    ----------
    data_dir : Path
        The base directory containing the 'preprocessed' and 'user' subdirectories with data files.
    user_id : int
        The unique identifier of the user for whom to generate recommendations.

    Returns
    -------
    movie_similarities_df : pd.DataFrame
        DataFrame with columns 'movieId' and 'similarity_score' for all unrated movies.
    """
    # --- Load preprocessed data ---
    pre_dir = data_dir.joinpath('preprocessed')
    user_dir = data_dir.joinpath('user')
    genres_df = pd.read_csv(pre_dir.joinpath('genre_preprocessed.csv'))
    unrated_movies_genres_df = pd.read_csv(user_dir.joinpath(f"{user_id}_user_unrated_movies.csv"))

    # --- Identify genre columns ---
    genre_columns = genres_df.columns.drop('movieId').tolist()

    # --- Normalize genre vectors for unrated movies ---
    movie_genre_vectors_raw = unrated_movies_genres_df[genre_columns]
    movie_l2_normalizer = Normalizer(norm='l2')
    normalized_movie_genre_vectors = movie_l2_normalizer.fit_transform(movie_genre_vectors_raw)
    normalized_movie_genres_df = pd.DataFrame(
        normalized_movie_genre_vectors,
        columns=genre_columns,
        index=unrated_movies_genres_df['movieId']
    ).reset_index()

    # --- Load normalized user profile ---
    user_profile_l2_normalized = pd.read_csv(user_dir.joinpath(f"{user_id}_user_profile.csv"))
    user_profile_vector = user_profile_l2_normalized.values.reshape(1, -1)

    # --- Compute cosine similarity between user profile and each unrated movie ---
    unrated_movie_vectors = normalized_movie_genres_df[genre_columns].values
    similarity_scores_array = cosine_similarity(user_profile_vector, unrated_movie_vectors)
    similarity_scores = similarity_scores_array[0]

    # --- Create DataFrame of movieId and similarity score ---
    movie_similarities_df = pd.DataFrame({
        'movieId': unrated_movies_genres_df['movieId'],
        'similarity_score': similarity_scores
    })

    # --- Save the movie similarities as CSV ---
    user_dir.mkdir(parents=True, exist_ok=True)
    output_path = user_dir.joinpath(f"{user_id}_movies_similiarities.csv")
    movie_similarities_df.to_csv(output_path, index=False)

    return movie_similarities_df


__all__ = ['recommend_by_genre_similarity']


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent.parent  # src/model
    data_dir = base_dir.joinpath('data')
    user_id = 1  # Example user ID, replace as needed
    recommendations = recommend_by_genre_similarity(data_dir, user_id)
