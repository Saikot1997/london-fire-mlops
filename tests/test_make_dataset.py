import pytest
import pandas as pd
import psycopg2
from io import StringIO
from src.data.init_database import delete_tables
from src.data.db_utils import connect_db
from src.data.update_database import (
    create_tables,
    insert_genres_and_get_map, insert_movies,
    insert_moviegenres, process_movie_chunk,
    process_ratings_chunk, process_tags_chunk, process_links_chunk
)
import pytest
import psycopg2
import os
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

TEST_DB_NAME = "test_movielens"

@pytest.fixture(scope="session")
def test_db():
    # Connect to default DB as admin to create the test DB
    admin_conn = psycopg2.connect(
        dbname="postgres",
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", 5432),
    )
    admin_conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = admin_conn.cursor()
    cur.execute(f"DROP DATABASE IF EXISTS {TEST_DB_NAME};")
    cur.execute(f"CREATE DATABASE {TEST_DB_NAME};")
    cur.close()
    admin_conn.close()

    # Connect to the test DB
    conn = psycopg2.connect(
        dbname=TEST_DB_NAME,
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", 5432),
    )

    yield conn

    # Cleanup
    conn.close()
    admin_conn = psycopg2.connect(
        dbname="postgres",
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", 5432),
    )
    admin_conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = admin_conn.cursor()
    cur.execute(f"DROP DATABASE IF EXISTS {TEST_DB_NAME};")
    cur.close()
    admin_conn.close()

@pytest.fixture(scope="function")
def db_connection(test_db):
    delete_tables(test_db)
    create_tables(test_db)
    yield test_db
    try:
        with test_db.cursor() as cur:
            cur.execute("""
                TRUNCATE TABLE moviegenres, ratings, tags, links, users, genres, movies
                RESTART IDENTITY CASCADE;
            """)
            test_db.commit()
    except psycopg2.Error:
        test_db.rollback()

def test_insert_genres_and_get_map(db_connection):
    genres = pd.Series(["Comedy", "Action", "Comedy"])
    genre_map = insert_genres_and_get_map(db_connection, genres)
    assert "Comedy" in genre_map and "Action" in genre_map
    assert isinstance(genre_map["Comedy"], int)

def test_insert_movies(db_connection):
    df = pd.DataFrame({
        "movieId": [1, 2],
        "title": ["Toy Story", "Jumanji"],
        "year": [1995, 1995]
    })
    insert_movies(db_connection, df)
    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM movies;")
        count = cur.fetchone()[0]
        assert count == 2

def test_insert_moviegenres(db_connection):
    # Make sure movies table has entries
    movies_df = pd.DataFrame({
        "movieId": [1],
        "title": ["Test Movie"],
        "year": [2000]
    })
    insert_movies(db_connection, movies_df)

    genres = pd.Series(["Comedy", "Fantasy"])
    genre_map = insert_genres_and_get_map(db_connection, genres)

    df = pd.DataFrame({"movieId": [1, 1], "genres": ["Comedy", "Fantasy"]})
    insert_moviegenres(db_connection, df, genre_map)

    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM moviegenres;")
        count = cur.fetchone()[0]
        assert count == 2

def test_process_movie_chunk(db_connection):
    df = pd.DataFrame({
        "movieId": [10],
        "title": ["Some Movie (2000)"],
        "genres": ["Comedy|Drama"]
    })
    process_movie_chunk(db_connection, df)
    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM movies WHERE movieId=10;")
        assert cur.fetchone()[0] == 1

def test_process_ratings_chunk(db_connection):
    # Pre-insert movie and user
    insert_movies(db_connection, pd.DataFrame({
        "movieId": [1],
        "title": ["Placeholder"],
        "year": [1999]
    }))
    with db_connection.cursor() as cur:
        cur.execute("INSERT INTO users (userId, username, password) VALUES (1, '', '')")
    db_connection.commit()

    # Now test
    df = pd.DataFrame({
        "userId": [1], "movieId": [1], "rating": [4.5], "timestamp": [1234567890]
    })
    process_ratings_chunk(db_connection, df)

    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM ratings WHERE userId=1;")
        assert cur.fetchone()[0] == 1


def test_process_tags_chunk(db_connection):
    # Pre-insert movie and user
    insert_movies(db_connection, pd.DataFrame({
        "movieId": [1],
        "title": ["Placeholder"],
        "year": [1999]
    }))
    with db_connection.cursor() as cur:
        cur.execute("INSERT INTO users (userId, username, password) VALUES (1, '', '')")
    db_connection.commit()

    df = pd.DataFrame({
        "userId": [1], "movieId": [1], "tag": ["funny"], "timestamp": [1234567890]
    })
    process_tags_chunk(db_connection, df)

    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM tags WHERE userId=1;")
        assert cur.fetchone()[0] == 1


def test_process_links_chunk(db_connection):
    # Pre-insert movie
    insert_movies(db_connection, pd.DataFrame({
        "movieId": [1],
        "title": ["Placeholder"],
        "year": [1999]
    }))

    df = pd.DataFrame({
        "movieId": [1], "imdbId": ["0114709"], "tmdbId": [862]
    })
    process_links_chunk(db_connection, df)

    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM links WHERE movieId=1;")
        assert cur.fetchone()[0] == 1

