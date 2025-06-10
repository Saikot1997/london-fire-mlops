import pytest
import pandas as pd
import psycopg2
from io import StringIO
from src.data.make_dataset import (
    connect_db, create_tables,
    insert_genres_and_get_map, insert_movies,
    insert_moviegenres, process_movie_chunk,
    process_ratings_chunk, process_tags_chunk, process_links_chunk
)

@pytest.fixture(scope="module")
def db_connection():
    conn = connect_db()
    create_tables(conn)
    yield conn
    conn.close()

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
    df = pd.DataFrame({
        "userId": [1], "movieId": [1], "rating": [4.5], "timestamp": [1234567890]
    })
    process_ratings_chunk(db_connection, df)
    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM ratings WHERE userId=1;")
        assert cur.fetchone()[0] == 1

def test_process_tags_chunk(db_connection):
    df = pd.DataFrame({
        "userId": [1], "movieId": [1], "tag": ["funny"], "timestamp": [1234567890]
    })
    process_tags_chunk(db_connection, df)
    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM tags WHERE userId=1;")
        assert cur.fetchone()[0] == 1

def test_process_links_chunk(db_connection):
    df = pd.DataFrame({
        "movieId": [1], "imdbId": ["0114709"], "tmdbId": [862]
    })
    process_links_chunk(db_connection, df)
    with db_connection.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM links WHERE movieId=1;")
        assert cur.fetchone()[0] == 1
