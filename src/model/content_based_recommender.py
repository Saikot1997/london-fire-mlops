from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from sklearn.preprocessing import Normalizer


def recommend_by_genre_similarity(data_dir, user_id):
    raw_data_dir = data_dir.joinpath('preprocessed')
    # movies = pd.read_csv(raw_data_dir.joinpath('movies_preprocessed.csv'))
    ratings_df = pd.read_csv(raw_data_dir.joinpath('ratings_preprocessed.csv'))
    genres_df = pd.read_csv(raw_data_dir.joinpath('genre_preprocessed.csv'))

    # Identify the genre columns.
    # A robust way is to get all columns from genres_df except 'movieId'.
    genre_columns = genres_df.columns.drop('movieId').tolist()

    user_data_dir = data_dir.joinpath('user')
    unrated_movies_genres_df = pd.read_csv(user_data_dir.joinpath(f"{user_id}_user_unrated_movies.csv"))

    # Each row in unrated_movies_genres_df (excluding 'movieId') is a movie's genre vector.
    # To prepare them for similarity comparison, especially if the user profile was L2 normalized,
    # it's good practice to also L2 normalize these movie genre vectors.

    # Extract only the genre columns for normalization
    movie_genre_vectors_raw = unrated_movies_genres_df[genre_columns]
    # Initialize the Normalizer for L2 normalization
    movie_l2_normalizer = Normalizer(norm='l2')
    # Apply L2 normalization to the movie genre vectors.
    # Note: Normalizer handles rows as samples, so no reshape needed for multiple rows.
    normalized_movie_genre_vectors = movie_l2_normalizer.fit_transform(movie_genre_vectors_raw)

    # Convert the normalized NumPy array back to a Pandas DataFrame for easier handling,
    # keeping the movieId as the index or a separate column.
    normalized_movie_genres_df = pd.DataFrame(
        normalized_movie_genre_vectors,
        columns=genre_columns,
        index=unrated_movies_genres_df['movieId']
    )
    normalized_movie_genres_df = normalized_movie_genres_df.reset_index()

    # Get normalized user profile from user_profile.csv
    user_profile_l2_normalized = pd.read_csv(user_data_dir.joinpath(f"{user_id}_user_profile.csv"))

    # Convert the user's normalized profile Series to a 2D NumPy array
    # because cosine_similarity expects 2D arrays.
    user_profile_vector = user_profile_l2_normalized.values.reshape(1, -1)

    # Extract only the genre columns from the normalized_movie_genres_df
    # for similarity calculation.
    unrated_movie_vectors = normalized_movie_genres_df[genre_columns].values

    # Calculate cosine similarity between the user's profile and all unrated movie genre vectors.
    # The result will be a 2D array where similarities[0][i] is the similarity
    # between the user profile and the i-th unrated movie.
    similarity_scores_array = cosine_similarity(user_profile_vector, unrated_movie_vectors)

    # The result is a 2D array, so we extract the first (and only) row.
    similarity_scores = similarity_scores_array[0]

    # Create a DataFrame to store movieId and its corresponding similarity score
    movie_similarities_df = pd.DataFrame({
        'movieId': unrated_movies_genres_df['movieId'],
        'similarity_score': similarity_scores
    })

    # Save the movie similiarities as CSV
    user_data_dir = data_dir.joinpath('user')
    user_data_dir.mkdir(parents=True, exist_ok=True)
    output_path = user_data_dir.joinpath(f"{user_id}_movies_similiarities.csv")
    movie_similarities_df.to_csv(output_path, index=False)


__all__ = ['recommend_by_genre_similarity']


if __name__ == "__main__":
    # if len(sys.argv) != 1:
    #    print("Usage: python build_user_profile.py <user_id>")
    #    sys.exit(1)
    # user_id = int(sys.argv[1])
    base_dir = Path(__file__).resolve().parent.parent.parent  # src/data
    data_dir = base_dir.joinpath('data')
    user_id = 1  # Example user ID, replace with actual user ID as needed
    recommendations = recommend_by_genre_similarity(data_dir, user_id)
