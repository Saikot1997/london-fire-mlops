from pathlib import Path
import pandas as pd
from numpy.linalg import norm


def build_user_profile(data_dir: Path, user_id: int) -> pd.DataFrame:
    """
    Build and save a normalized user profile vector based on the user's movie ratings and genres.

    This function loads preprocessed ratings and genre data, computes a weighted sum of genres for all movies
    rated by the user (weighted by the user's rating), and then L2-normalizes the resulting profile vector.
    The normalized profile is saved as a CSV and also returned as a DataFrame.

    Parameters
    ----------
    data_dir : Path
        The base directory containing the 'preprocessed' subdirectory with ratings and genre CSVs.
    user_id : int
        The unique identifier of the user for whom to build the profile.

    Returns
    -------
    user_profile_l2_normalized : pd.DataFrame
        A single-row DataFrame with genre columns, containing the L2-normalized user profile vector.
    """
    # --- Load preprocessed data ---
    pre_dir = data_dir.joinpath('preprocessed')
    ratings_df = pd.read_csv(pre_dir.joinpath('ratings_preprocessed.csv'))
    genres_df = pd.read_csv(pre_dir.joinpath('genre_preprocessed.csv'))

    # --- Filter ratings for the target user ---
    user_ratings_df = ratings_df[ratings_df['userId'] == user_id]

    # --- Merge user ratings with genre info ---
    user_rated_movies_genres_df = pd.merge(user_ratings_df, genres_df, on='movieId', how='left')
    genre_columns = genres_df.columns.drop('movieId').tolist()

    # --- Weight genres by rating ---
    weighted_genres_df = user_rated_movies_genres_df.copy()
    weighted_genres_df.loc[:, genre_columns] = weighted_genres_df[genre_columns].multiply(
        weighted_genres_df['rating'], axis=0
    )

    # --- Sum weighted genres to get the user profile vector ---
    user_rated_genres_profile = weighted_genres_df[genre_columns].sum()
    user_profile_array = user_rated_genres_profile.values.reshape(1, -1)

    # --- L2 normalize the user profile vector ---
    l2 = norm(user_profile_array)
    if l2 == 0:
        user_profile_l2_normalized = pd.DataFrame(user_profile_array, columns=genre_columns)
    else:
        user_profile_l2_normalized = pd.DataFrame(user_profile_array / l2, columns=genre_columns)

    # --- Save the normalized user profile as CSV ---
    output_dir = data_dir.joinpath('user')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir.joinpath(f"{user_id}_user_profile.csv")
    user_profile_l2_normalized.to_csv(output_path, index=False)

    return user_profile_l2_normalized


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent.parent  # src/model
    data_dir = base_dir.joinpath('data')
    user_id = 1  # Example user ID, replace as needed
    build_user_profile(data_dir, user_id)


__all__ = ['build_user_profile']
