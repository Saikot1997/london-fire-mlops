
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from pathlib import Path
from dotenv import load_dotenv
import os
import bcrypt

CHUNKSIZE = 10_000

# TO DO: Remove hard coded dataset name
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "ml-latest-small"

# Load environment variables from .env
load_dotenv()


DB_CONFIG = dict(
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432))
)


def connect_db():
    return psycopg2.connect(**DB_CONFIG)


def create_tables(conn):
    with conn.cursor() as cur:
        print("Dropping existing tables (if any)...")
        cur.execute("""
            DROP TABLE IF EXISTS moviegenres CASCADE;
            DROP TABLE IF EXISTS ratings CASCADE;
            DROP TABLE IF EXISTS users CASCADE;
            DROP TABLE IF EXISTS tags CASCADE;
            DROP TABLE IF EXISTS links CASCADE;
            DROP TABLE IF EXISTS genres CASCADE;
            DROP TABLE IF EXISTS movies CASCADE;
        """)

        print("Creating new schema...")
        cur.execute("""
                CREATE TABLE movies (
                movieId INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                year INTEGER
            );

            CREATE TABLE genres (
                genreId SERIAL PRIMARY KEY,
                name TEXT UNIQUE NOT NULL
            );

            CREATE TABLE movieGenres (
                movieId INTEGER NOT NULL,
                genreId INTEGER NOT NULL,
                PRIMARY KEY (movieId, genreId),
                FOREIGN KEY (movieId) REFERENCES movies(movieId) ON DELETE CASCADE,
                FOREIGN KEY (genreId) REFERENCES genres(genreId) ON DELETE CASCADE
            );
            
            CREATE TABLE users (
                userId SERIAL PRIMARY KEY,
                username TEXT,
                password TEXT
            );

            CREATE TABLE ratings (
                userId INTEGER NOT NULL,
                movieId INTEGER NOT NULL,
                rating DOUBLE PRECISION NOT NULL,
                timestamp BIGINT,
                PRIMARY KEY (userId, movieId),
                FOREIGN KEY (movieId) REFERENCES movies(movieId)
            );

            CREATE TABLE tags (
                userId INTEGER,
                movieId INTEGER NOT NULL,
                tag TEXT NOT NULL,
                timestamp BIGINT,
                FOREIGN KEY (movieId) REFERENCES movies(movieId)
            );

            CREATE TABLE links (
                movieId INTEGER PRIMARY KEY,
                imdbId TEXT,
                tmdbId INTEGER,
                FOREIGN KEY (movieId) REFERENCES movies(movieId)
            );
        """)

        conn.commit()
        print("Tables created successfully.")
        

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
            ON CONFLICT DO NOTHING;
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


def resync_userid(conn):
    # for setting it to largest id: SELECT setval('users_userid_seq', (SELECT MAX(userid) FROM users));
    with conn.cursor() as cur:
        cur.execute("""
            SELECT setval(
            'users_userid_seq',
            10000
            );
        """)


def hash_pw(pw):
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def add_test_users(conn):
    users = [{'username': 'user1', 
             'password': 'pw1'}]
    rows = [
        (user['username'], hash_pw(user['password']))
        for user in users
    ]
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO users (username, password) VALUES %s;
        """, rows)
    print(f"added test user(s) {users}")
    

def main():
    print("Connecting to database ...")
    
    with connect_db() as conn:
        create_tables(conn)
                
        movies_csv = DATA_PATH / "movies.csv"
        ratings_csv = DATA_PATH / "ratings.csv"
        tags_csv = DATA_PATH / "tags.csv"
        links_csv = DATA_PATH / "links.csv"
        
        print(f"Populating DB with data from {movies_csv}")
        for chunk in pd.read_csv(movies_csv, chunksize=CHUNKSIZE):
            process_movie_chunk(conn, chunk)
        print("Done loading movies and genres.")
        
        print(f"Populating DB with data from {ratings_csv}")
        for chunk in pd.read_csv(ratings_csv, chunksize=CHUNKSIZE):
            process_ratings_chunk(conn, chunk)
            process_users_chunk(conn, chunk)
        print("Done loading ratings.")
        
        print(f"Populating DB with data from {tags_csv}")
        for chunk in pd.read_csv(tags_csv, chunksize=CHUNKSIZE):
            process_tags_chunk(conn, chunk)
            process_users_chunk(conn, chunk)
        print("Done loading tags.")
        
        print(f"Populating DB with data from {links_csv}")
        for chunk in pd.read_csv(links_csv, chunksize=CHUNKSIZE):
            process_links_chunk(conn, chunk)
        print("Done loading links.")
        
        resync_userid(conn)
        
        add_test_users(conn)


if __name__ == "__main__":
    main()
