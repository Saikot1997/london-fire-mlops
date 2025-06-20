import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from pathlib import Path


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads, preprocesses, and saves movie and rating data for a recommender system.

    This function reads raw movie and rating CSV files, splits and one-hot encodes movie genres,
    removes unnecessary columns, and saves the preprocessed data to disk. It returns the processed
    DataFrames for further use in analysis or modeling.

    Parameters
    ----------
    data_dir : Path
        The base directory containing the 'raw' and 'preprocessed' subdirectories for data files.

    Returns
    -------
    movies : pd.DataFrame
        The preprocessed movies DataFrame with genres split into lists.
    ratings : pd.DataFrame
        The preprocessed ratings DataFrame.
    genre_df : pd.DataFrame
        The one-hot encoded genre DataFrame, indexed by movieId.
    """
    # Set up paths
    raw_data_dir = data_dir.joinpath('raw')
    preprocessed_data_dir = data_dir.joinpath('preprocessed')
    preprocessed_data_dir.mkdir(parents=True, exist_ok=True)

    # Load raw data
    movies = pd.read_csv(raw_data_dir.joinpath('movies.csv'))
    ratings = pd.read_csv(raw_data_dir.joinpath('ratings.csv'))

    # Preprocess genres: split and one-hot encode
    movies['genres'] = movies['genres'].str.split('|')
    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(movies['genres'])
    genre_df = pd.DataFrame(genre_matrix, columns=mlb.classes_, index=movies['movieId'])
    # Remove column if present
    genre_df.drop(columns=['(no genres listed)'], inplace=True, errors='ignore')

    # Save preprocessed data
    movies.to_csv(preprocessed_data_dir.joinpath('movies_preprocessed.csv'), index=False)
    ratings.to_csv(preprocessed_data_dir.joinpath('ratings_preprocessed.csv'), index=False)
    genre_df.to_csv(preprocessed_data_dir.joinpath('genre_preprocessed.csv'))

    return movies, ratings, genre_df


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent.parent  # src/data
    data_dir = base_dir.joinpath('data')

    load_data(data_dir)


__all__ = ['load_data']
