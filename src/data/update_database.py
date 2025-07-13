import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from pathlib import Path
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import connect_db
from src.data.download_raw_data import download_raw_data
from dotenv import load_dotenv
import os
import bcrypt

load_dotenv()
MOVIELENS_DATASET = os.getenv("MOVIELENS_DATASET", "ml-latest-small")
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / MOVIELENS_DATASET
CHUNKSIZE = 10_000

def create_tables(conn):
    with conn.cursor() as cur:
        print("Creating tables if they do not exist ...")
        cur.execute("""
                CREATE TABLE IF NOT EXISTS movies (
                movieId SERIAL PRIMARY KEY,
                title TEXT NOT NULL,
                year INTEGER
            );

            CREATE TABLE IF NOT EXISTS genres (
                genreId SERIAL PRIMARY KEY,
                name TEXT UNIQUE NOT NULL
            );

            CREATE TABLE IF NOT EXISTS movieGenres (
                movieId INTEGER NOT NULL,
                genreId INTEGER NOT NULL,
                PRIMARY KEY (movieId, genreId),
                FOREIGN KEY (movieId) REFERENCES movies(movieId),
                FOREIGN KEY (genreId) REFERENCES genres(genreId)
            );
            
            CREATE TABLE IF NOT EXISTS users (
                userId SERIAL PRIMARY KEY,
                username TEXT,
                password TEXT
            );

            CREATE TABLE IF NOT EXISTS ratings (
                userId INTEGER NOT NULL,
                movieId INTEGER NOT NULL,
                rating REAL NOT NULL,
                timestamp BIGINT,
                PRIMARY KEY (userId, movieId),
                FOREIGN KEY (userId) REFERENCES users(userId),
                FOREIGN KEY (movieId) REFERENCES movies(movieId)
            );

            CREATE TABLE IF NOT EXISTS tags (
                userId INTEGER,
                movieId INTEGER NOT NULL,
                tag TEXT NOT NULL,
                timestamp BIGINT,
                FOREIGN KEY (movieId) REFERENCES movies(movieId)
            );

            CREATE TABLE IF NOT EXISTS links (
                movieId INTEGER PRIMARY KEY,
                imdbId TEXT,
                tmdbId INTEGER,
                FOREIGN KEY (movieId) REFERENCES movies(movieId)
            );
        """)
        conn.commit()
        

def resync_userid(conn):
    # for setting it to largest id: SELECT setval('users_userid_seq', (SELECT MAX(userid) FROM users));
    with conn.cursor() as cur:
        cur.execute("""
            SELECT setval(
            'users_userid_seq',
            10000
            );
        """)
        

def insert_genres_and_get_map(conn, genre_series):
    """Insert unique genres into the genres table and return a {genreName: genreId} map"""
    unique_genres = pd.DataFrame({'name': genre_series.unique()})
    with conn.cursor() as cur:
        for genre in unique_genres['name']:
            cur.execute("""
                INSERT INTO genres (name) VALUES (%s)
                ON CONFLICT (name) DO NOTHING;
            """, (genre,))
        conn.commit()

        cur.execute("SELECT genreId, name FROM genres;")
        genre_map = {name: gid for gid, name in cur.fetchall()}
    return genre_map


def insert_movies(conn, movies_df):
    # Workaround because pandas' nan and psycopg2 none don't want to collaborate properly for 'year'
    rows = [
        (int(mid), str(title), int(year) if pd.notna(year) else None)
        for mid, title, year in movies_df[['movieId', 'title', 'year']].itertuples(index=False)
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO movies (movieId, title, year) VALUES %s
            ON CONFLICT (movieId) DO NOTHING;
        """, rows)
        
    conn.commit()


def insert_moviegenres(conn, exploded_df, genre_map):
    records = [
        (int(row['movieId']), genre_map[row['genres']])
        for _, row in exploded_df.iterrows()
        if row['genres'] in genre_map
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO moviegenres (movieId, genreId) VALUES %s
            ON CONFLICT DO NOTHING;
        """, records)
    conn.commit()
    
        
def process_movie_chunk(conn, chunk):
    # Extract title and year into new columns
    chunk[["title", "year"]] = chunk["title"].str.extract(r"^(.*)\s+\((\d{4})\)\s*$")
    # Convert year to integer (handle missing values safely)
    chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce").round().astype("Int64")

    # Extract genres
    chunk['genres'] = chunk['genres'].str.split('|')
    exploded = chunk[['movieId', 'genres']].explode('genres').dropna()
    genre_map = insert_genres_and_get_map(conn, exploded['genres'])
    
    insert_movies(conn, chunk[['movieId', 'title', 'year']])
    insert_moviegenres(conn, exploded, genre_map)


def process_users_chunk(conn, chunk):
    rows = [
        (int(row[0]), "", "")
        for row in chunk.itertuples(index=False)
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO users (userId, username, password) VALUES %s
            ON CONFLICT DO NOTHING;
        """, rows)
    conn.commit()
    
    
def process_tags_chunk(conn, chunk):
    rows = [
        (int(uid), int(mid), str(tag), int(ts))
        for uid, mid, tag, ts in chunk.itertuples(index=False)
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO tags (userId, movieId, tag, timestamp) VALUES %s
            ON CONFLICT DO NOTHING;
        """, rows)
    conn.commit()
    
    
def process_ratings_chunk(conn, chunk):
    rows = [
        (int(uid), int(mid), float(rating), int(ts))
        for uid, mid, rating, ts in chunk.itertuples(index=False)
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO ratings (userId, movieId, rating, timestamp) VALUES %s
            ON CONFLICT (userId, movieId) DO UPDATE
                SET rating = EXCLUDED.rating,
                    timestamp = EXCLUDED.timestamp
                WHERE ratings.timestamp < EXCLUDED.timestamp;
        """, rows)
    conn.commit()


def process_links_chunk(conn, chunk):
    rows = [
        (int(mid), str(imdb), int(tmdb) if pd.notna(tmdb) else None)
        for mid, imdb, tmdb in chunk.itertuples(index=False)
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO links (movieId, imdbId, tmdbId) VALUES %s
            ON CONFLICT (movieId) DO NOTHING;
        """, rows)
    conn.commit()


def update_database(conn, data_path=DATA_PATH):
    
    print("Updating database with new data...")
    
    movies_csv = data_path / "movies.csv"
    ratings_csv = data_path / "ratings.csv"
    tags_csv = data_path / "tags.csv"
    links_csv = data_path / "links.csv"
    
    # Check if any file is missing
    if not all(f.exists() for f in [movies_csv, ratings_csv, tags_csv, links_csv]):
        print("Some raw data files are missing. Downloading...")
        download_raw_data()
    
    print(f"Populating DB with data from {movies_csv}")
    for chunk in pd.read_csv(movies_csv, chunksize=CHUNKSIZE):
        process_movie_chunk(conn, chunk)
    print("Done loading movies and genres.")
    
    print(f"Populating DB with data from {ratings_csv}")
    for chunk in pd.read_csv(ratings_csv, chunksize=CHUNKSIZE):
        process_users_chunk(conn, chunk)
        process_ratings_chunk(conn, chunk)
    print("Done loading ratings.")
    
    print(f"Populating DB with data from {tags_csv}")
    for chunk in pd.read_csv(tags_csv, chunksize=CHUNKSIZE):
        process_users_chunk(conn, chunk)
        process_tags_chunk(conn, chunk)
    print("Done loading tags.")
    
    print(f"Populating DB with data from {links_csv}")
    for chunk in pd.read_csv(links_csv, chunksize=CHUNKSIZE):
        process_links_chunk(conn, chunk)
    print("Done loading links.")
    
    resync_userid(conn)
    

def hash_pw(pw):
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def add_test_users(conn):
    users = [{'userid': 10000,
              'username': 'user1', 
              'password': 'pw1'}]
    rows = [
        (user['userid'], user['username'], hash_pw(user['password']))
        for user in users
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO users (userid, username, password) VALUES %s
            ON CONFLICT DO NOTHING;
        """, rows)
    print(f"added test user(s) {users}")
    

def main():
    print("Connecting to database ...")
    
    with connect_db() as conn:
        download_raw_data()
        create_tables(conn)
        update_database(conn, DATA_PATH)
        add_test_users(conn)
        
        print("Database update complete.")
        
        
if __name__ == "__main__":
    main()