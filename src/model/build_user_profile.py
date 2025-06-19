from pathlib import Path
import pandas as pd
from sklearn.preprocessing import Normalizer
from numpy.linalg import norm


def build_user_profile(data_dir, user_id):
    """
    Generates a user profile vector representing the user's movie preferences based on their past ratings.

    This function calculates a weighted average of movie genres for a given user. It works by:
    1. Selecting all movies rated by the user.
    2. Retrieving the genre information for each rated movie.
    3. Multiplying each genre vector by the user's rating for that movie (giving more weight to movies the user liked).
    4. Summing these weighted genre vectors and dividing by the total sum of the user's ratings
       to normalize the profile.

    The resulting profile is a vector where each value indicates the user's affinity for a particular genre,
    based on their own ratings.

    Args:
        user_id (int): The unique identifier of the user.

    Returns:
        numpy.ndarray: A 2D array (shape: 1 x number of genres) representing the user's genre preferences.
    """
    raw_data_dir = data_dir.joinpath('preprocessed')
    # movies = pd.read_csv(raw_data_dir.joinpath('movies_preprocessed.csv'))
    ratings_df = pd.read_csv(raw_data_dir.joinpath('ratings_preprocessed.csv'))
    genres_df = pd.read_csv(raw_data_dir.joinpath('genre_preprocessed.csv'))

    # Filter the ratings_df to get all movies rated by the target user.
    # This creates a new DataFrame containing only the rows for the specified user.
    user_ratings_df = ratings_df[ratings_df['userId'] == user_id]

    # Merge user_ratings_df with genres_df using 'movieId' as the common key.
    # This operation will add the genre columns from genres_df to user_ratings_df
    # for each movie the user has rated.
    user_rated_movies_genres_df = pd.merge(user_ratings_df, genres_df, on='movieId', how='left')

    # Identify the genre columns.
    # A robust way is to get all columns from genres_df except 'movieId'.
    genre_columns = genres_df.columns.drop('movieId').tolist()

    # Create a copy to avoid SettingWithCopyWarning if you plan to modify in place later,
    # or create a new DataFrame directly.
    weighted_genres_df = user_rated_movies_genres_df.copy()

    # Multiply each genre column by the 'rating' for that row.
    # We use .loc to ensure we are operating on a copy and prevent warnings,
    # and to be explicit about which columns are being updated.
    weighted_genres_df.loc[:, genre_columns] = weighted_genres_df[genre_columns].multiply(
        weighted_genres_df['rating'], axis=0
    )

    # Drop the 'timestamp' and original 'rating' columns if they are no longer needed
    # in this specific DataFrame, as their information is now embedded in the weighted genres.
    columns_to_drop = [col for col in ['timestamp', 'rating'] if col in weighted_genres_df.columns]
    weighted_genres_df = weighted_genres_df.drop(columns=columns_to_drop)

    # Sum up the weighted genre values across all movies rated by the user.
    # This results in a Series where the index is the genre name and the value is the total weighted score.
    user_rated_genres_profile = weighted_genres_df[genre_columns].sum()

    # Convert the Pandas Series to a NumPy array and reshape for scikit-learn scalers
    # Scalers in scikit-learn expect a 2D array (n_samples, n_features)
    # Here, n_samples is 1 (one user profile), and n_features is the number of genres.
    user_profile_array = user_rated_genres_profile.values.reshape(1, -1)

    # Use L2 Normalization (Unit Vector).
    # ANOTHER OPTION IS Min-Max Scaling.
    # Initialize the Normalizer (default is L2 normalization)
    l2_normalizer = Normalizer(norm='l2')

    # Fit and transform the user's rated genres profile
    scaled_profile_l2 = l2_normalizer.fit_transform(user_profile_array)

    # Convert back to a Pandas Series
    user_profile_l2_normalized = pd.Series(scaled_profile_l2[0], index=genre_columns)
    # L2 normalize the user profile vector and return as DataFrame with genre columns

    l2 = norm(user_profile_array)
    if l2 == 0:
        user_profile_l2_normalized = pd.DataFrame(user_profile_array, columns=genre_columns)
    else:
        user_profile_l2_normalized = pd.DataFrame(user_profile_array / l2, columns=genre_columns)
   
    # Save the normalized user profile as CSV
    output_dir = data_dir.joinpath('user')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir.joinpath(f"{user_id}_user_profile.csv")
    user_profile_l2_normalized.to_csv(output_path, index=False)


if __name__ == "__main__":
    # if len(sys.argv) != 1:
    #    print("Usage: python build_user_profile.py <user_id>")
    #    sys.exit(1)
    # user_id = int(sys.argv[1])
    base_dir = Path(__file__).resolve().parent.parent.parent  # src/data
    data_dir = base_dir.joinpath('data')
    user_id = 1  # Example user ID, replace with actual user ID as needed
    build_user_profile(data_dir, user_id)


__all__ = ['build_user_profile']
