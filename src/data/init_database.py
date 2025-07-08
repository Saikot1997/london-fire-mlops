import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from pathlib import Path
import os
import bcrypt
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine, connect_db
from src.data.update_database import update_database, add_test_users
from dotenv import load_dotenv

load_dotenv()
MOVIELENS_DATASET = os.getenv("MOVIELENS_DATASET", "ml-latest-small")
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / MOVIELENS_DATASET


def init_tables(conn):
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


# def hash_pw(pw):
#     return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


# def add_test_users(conn):
#     users = [{'username': 'user1', 
#              'password': 'pw1'}]
#     rows = [
#         (user['username'], hash_pw(user['password']))
#         for user in users
#     ]
#     with conn.cursor() as cur:
#         execute_values(cur, """
#             INSERT INTO users (username, password) VALUES %s
#             ON CONFLICT (username) DO NOTHING;
#         """, rows)
#     print(f"added test user(s) {users}")


def main():
    print("Connecting to database ...")
    
    with connect_db() as conn:
        init_tables(conn)
        update_database(conn, data_path=DATA_PATH)
        add_test_users(conn)


if __name__ == "__main__":
    main()
