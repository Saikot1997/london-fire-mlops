from pathlib import Path
import numpy as np
import pandas as pd


def identify_unrated_movies(data_dir: Path, user_id: int) -> pd.DataFrame:
    """
    Identify and save all movies that a user has not rated, along with their genre information.

    This function loads preprocessed movie, genre, and rating data, determines which movies the specified
    user has not rated, and saves the genre information for these unrated movies to a CSV file. The resulting
    DataFrame is also returned for further use.

    Parameters
    ----------
    data_dir : Path
        The base directory containing the 'preprocessed' subdirectory with movies, genres, and ratings CSVs.
    user_id : int
        The unique identifier of the user for whom to find unrated movies.

    Returns
    -------
    unrated_movies_genres_df : pd.DataFrame
        DataFrame containing genre information for all movies the user has not rated.
    """
    # --- Load preprocessed data ---
    pre_dir = data_dir.joinpath('preprocessed')
    movies_df = pd.read_csv(pre_dir.joinpath('movies_preprocessed.csv'))
    genres_df = pd.read_csv(pre_dir.joinpath('genre_preprocessed.csv'))
    ratings_df = pd.read_csv(pre_dir.joinpath('ratings_preprocessed.csv'))

    # --- Get all movie IDs and those rated by the user ---
    all_movie_ids = set(movies_df['movieId'].unique())
    rated_movie_ids = set(ratings_df[ratings_df['userId'] == user_id]['movieId'].unique())

    # --- Find unrated movie IDs ---
    unrated_movie_ids = np.array(list(all_movie_ids - rated_movie_ids))

    # --- Filter genres for unrated movies ---
    unrated_movies_genres_df = genres_df[genres_df['movieId'].isin(unrated_movie_ids)].copy()

    # --- Save the unrated movies as CSV ---
    user_data_dir = data_dir.joinpath('user')
    user_data_dir.mkdir(parents=True, exist_ok=True)
    output_path = user_data_dir.joinpath(f"{user_id}_user_unrated_movies.csv")
    unrated_movies_genres_df.to_csv(output_path, index=False)

    return unrated_movies_genres_df


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent.parent  # src/model
    data_dir = base_dir.joinpath('data')
    user_id = 1  # Example user ID, replace as needed
    identify_unrated_movies(data_dir, user_id)


__all__ = ['identify_unrated_movies']