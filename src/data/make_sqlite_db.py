import pandas as pd
from pathlib import Path
import os
import sqlite3

CHUNKSIZE = 50_000
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "ml-latest-small"
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "preprocessed" / "movielens.db"

def connect_db():
    print(f"Connecting to database {DB_PATH}")
    
    # Ensure parent directory exists before resolving the full path
    db_dir = DB_PATH.parent
    db_dir.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(DB_PATH.resolve()))


def create_tables(conn):
    cur = conn.cursor()
    try:
        print("Dropping existing tables (if any)...")
        cur.executescript("""
            DROP TABLE IF EXISTS moviegenres;
            DROP TABLE IF EXISTS ratings;
            DROP TABLE IF EXISTS tags;
            DROP TABLE IF EXISTS links;
            DROP TABLE IF EXISTS genres;
            DROP TABLE IF EXISTS movies;
        """)

        print("Creating new schema...")
        cur.executescript("""
            CREATE TABLE movies (
                movieId INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                year INTEGER
            );

            CREATE TABLE genres (
                genreId INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL
            );

            CREATE TABLE moviegenres (
                movieId INTEGER NOT NULL,
                genreId INTEGER NOT NULL,
                PRIMARY KEY (movieId, genreId),
                FOREIGN KEY (movieId) REFERENCES movies(movieId) ON DELETE CASCADE,
                FOREIGN KEY (genreId) REFERENCES genres(genreId) ON DELETE CASCADE
            );

            CREATE TABLE ratings (
                userId INTEGER NOT NULL,
                movieId INTEGER NOT NULL,
                rating REAL NOT NULL,
                timestamp INTEGER,
                PRIMARY KEY (userId, movieId),
                FOREIGN KEY (movieId) REFERENCES movies(movieId)
            );

            CREATE TABLE tags (
                userId INTEGER,
                movieId INTEGER NOT NULL,
                tag TEXT NOT NULL,
                timestamp INTEGER,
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
    finally:
        cur.close()


def insert_genres_and_get_map(conn, genre_series):
    unique_genres = pd.DataFrame({'name': genre_series.unique()})
    cur = conn.cursor()
    try:
        for genre in unique_genres['name']:
            cur.execute("""
                INSERT INTO genres (name) VALUES (?)
                ON CONFLICT (name) DO NOTHING;
            """, (genre,))
        conn.commit()

        cur.execute("SELECT genreId, name FROM genres;")
        genre_map = {name: gid for gid, name in cur.fetchall()}
        return genre_map
    finally:
        cur.close()


def insert_movies(conn, movies_df):
    rows = [
        (int(mid), str(title), int(year) if pd.notna(year) else None)
        for mid, title, year in movies_df[['movieId', 'title', 'year']].itertuples(index=False)
    ]
    cur = conn.cursor()
    try:
        cur.executemany("""
            INSERT INTO movies (movieId, title, year) VALUES (?, ?, ?)
            ON CONFLICT (movieId) DO NOTHING;
        """, rows)
        conn.commit()
    finally:
        cur.close()


def insert_moviegenres(conn, exploded_df, genre_map):
    records = [
        (int(row['movieId']), genre_map[row['genres']])
        for _, row in exploded_df.iterrows()
        if row['genres'] in genre_map
    ]
    cur = conn.cursor()
    try:
        cur.executemany("""
            INSERT OR IGNORE INTO moviegenres (movieId, genreId) VALUES (?, ?);
        """, records)
        conn.commit()
    finally:
        cur.close()


def process_movie_chunk(conn, chunk):
    chunk[["title", "year"]] = chunk["title"].str.extract(r"^(.*)\s+\((\d{4})\)\s*$")
    chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce").round().astype("Int64")
    chunk['genres'] = chunk['genres'].str.split('|')
    exploded = chunk[['movieId', 'genres']].explode('genres').dropna()
    genre_map = insert_genres_and_get_map(conn, exploded['genres'])
    insert_movies(conn, chunk[['movieId', 'title', 'year']])
    insert_moviegenres(conn, exploded, genre_map)


def process_tags_chunk(conn, chunk):
    rows = [
        (int(uid), int(mid), str(tag), int(ts))
        for uid, mid, tag, ts in chunk.itertuples(index=False)
    ]
    cur = conn.cursor()
    try:
        cur.executemany("""
            INSERT OR IGNORE INTO tags (userId, movieId, tag, timestamp) VALUES (?, ?, ?, ?);
        """, rows)
        conn.commit()
    finally:
        cur.close()


def process_ratings_chunk(conn, chunk):
    rows = [
        (int(uid), int(mid), float(rating), int(ts))
        for uid, mid, rating, ts in chunk.itertuples(index=False)
    ]
    cur = conn.cursor()
    try:
        cur.executemany("""
            INSERT OR IGNORE INTO ratings (userId, movieId, rating, timestamp) VALUES (?, ?, ?, ?);
        """, rows)
        conn.commit()
    finally:
        cur.close()


def process_links_chunk(conn, chunk):
    rows = [
        (int(mid), str(imdb), int(tmdb) if pd.notna(tmdb) else None)
        for mid, imdb, tmdb in chunk.itertuples(index=False)
    ]
    cur = conn.cursor()
    try:
        cur.executemany("""
            INSERT OR IGNORE INTO links (movieId, imdbId, tmdbId) VALUES (?, ?, ?);
        """, rows)
        conn.commit()
    finally:
        cur.close()


def main():   
    with connect_db() as conn:
        create_tables(conn)

        for name, func in [
            ("movies.csv", process_movie_chunk),
            ("ratings.csv", process_ratings_chunk),
            ("tags.csv", process_tags_chunk),
            ("links.csv", process_links_chunk),
        ]:
            path = DATA_PATH / name
            print(f"Populating DB with data from {path}")
            for chunk in pd.read_csv(path, chunksize=CHUNKSIZE):
                func(conn, chunk)
            print(f"Done loading {name}.")


if __name__ == "__main__":
    main()
