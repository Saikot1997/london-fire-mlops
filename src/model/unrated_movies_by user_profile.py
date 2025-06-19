from pathlib import Path
import numpy as np
import pandas as pd


def identify_unrated_movies(data_dir, user_id):
    preprocessed_data_dir = data_dir.joinpath('preprocessed')
    movies_df = pd.read_csv(preprocessed_data_dir.joinpath('movies_preprocessed.csv'))
    genres_df = pd.read_csv(preprocessed_data_dir.joinpath('genre_preprocessed.csv'))
    ratings_df = pd.read_csv(preprocessed_data_dir.joinpath('ratings_preprocessed.csv'))

    # Extract all unique movieIds from movies_df.
    # Using .unique() on the 'movieId' column returns a NumPy array of unique IDs.
    all_movie_ids = movies_df['movieId'].unique()

    # Filter the ratings_df to get all movies rated by the target user.
    # This creates a new DataFrame containing only the rows for the specified user.
    user_ratings_df = ratings_df[ratings_df['userId'] == user_id]

    # Extract all unique movieIds from the user_ratings_df.
    # Using .unique() on the 'movieId' column will give us an array of movie IDs
    # that the specific user has already rated.
    rated_movie_ids = user_ratings_df['movieId'].unique()

    # Convert arrays to sets for efficient set difference operation.
    # Using sets is generally more performant for finding differences between collections.
    set_all_movie_ids = set(all_movie_ids)
    set_rated_movie_ids = set(rated_movie_ids)

    # Find the movie IDs that are in 'all_movie_ids' but not in 'rated_movie_ids'.
    unrated_movie_ids = list(set_all_movie_ids - set_rated_movie_ids)

    # Convert the list back to a NumPy array for consistency if preferred,
    # though a list is perfectly fine for subsequent steps.
    unrated_movie_ids = np.array(unrated_movie_ids)

    # Filter genres_df to include only the movie IDs that the user has NOT rated.
    # We use the .isin() method to select rows where 'movieId' is in the unrated_movie_ids list.
    unrated_movies_genres_df = genres_df[genres_df['movieId'].isin(unrated_movie_ids)].copy()

    # Save the unrated movies as CSV
    user_data_dir = data_dir.joinpath('user')
    user_data_dir.mkdir(parents=True, exist_ok=True)
    output_path = user_data_dir.joinpath(f"{user_id}_user_unrated_movies.csv")
    unrated_movies_genres_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    # if len(sys.argv) != 1:
    #    print("Usage: python identify_unrated_movies.py <user_id>")
    #    sys.exit(1)
    # user_id = int(sys.argv[1])
    base_dir = Path(__file__).resolve().parent.parent.parent  # src/data
    data_dir = base_dir.joinpath('data')
    user_id = 1  # Example user ID, replace with actual user ID as needed
    identify_unrated_movies(data_dir, user_id)


__all__ = ['identify_unrated_movies']