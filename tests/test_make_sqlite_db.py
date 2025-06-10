import sqlite3
import pandas as pd
import tempfile
import os
from pathlib import Path
import pytest

from src.data.make_sqlite_db import (
    create_tables,
    process_movie_chunk,
    process_ratings_chunk,
    process_tags_chunk,
    process_links_chunk,
)

@pytest.fixture
def sqlite_conn():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        create_tables(conn)
        yield conn
        conn.close()

def test_process_movie_chunk(sqlite_conn):
    df = pd.DataFrame({
        "movieId": [1, 2],
        "title": ["Toy Story (1995)", "Jumanji (1995)"],
        "genres": ["Adventure|Animation|Children|Comedy|Fantasy", "Adventure|Children|Fantasy"]
    })
    process_movie_chunk(sqlite_conn, df)

    cur = sqlite_conn.cursor()
    cur.execute("SELECT COUNT(*) FROM movies;")
    assert cur.fetchone()[0] == 2

    cur.execute("SELECT COUNT(*) FROM genres;")
    assert cur.fetchone()[0] >= 5

    cur.execute("SELECT COUNT(*) FROM moviegenres;")
    assert cur.fetchone()[0] >= 8

def test_process_ratings_chunk(sqlite_conn):
    # Insert required movie for FK constraint
    sqlite_conn.execute("INSERT INTO movies (movieId, title, year) VALUES (1, 'Test Movie', 2020);")
    
    df = pd.DataFrame({
        "userId": [1],
        "movieId": [1],
        "rating": [4.5],
        "timestamp": [964982703]
    })
    process_ratings_chunk(sqlite_conn, df)

    result = sqlite_conn.execute("SELECT * FROM ratings WHERE movieId = 1;").fetchall()
    assert len(result) == 1
    assert result[0][:3] == (1, 1, 4.5)


def test_process_tags_chunk(sqlite_conn):
    sqlite_conn.execute("INSERT INTO movies (movieId, title, year) VALUES (1, 'Test Movie', 2020);")
    
    df = pd.DataFrame({
        "userId": [1],
        "movieId": [1],
        "tag": ["funny"],
        "timestamp": [964982703]
    })
    process_tags_chunk(sqlite_conn, df)

    result = sqlite_conn.execute("SELECT * FROM tags WHERE movieId = 1;").fetchall()
    assert len(result) == 1
    assert result[0][:3] == (1, 1, "funny")

def test_process_links_chunk(sqlite_conn):
    sqlite_conn.execute("INSERT INTO movies (movieId, title, year) VALUES (1, 'Test Movie', 2020);")
    
    df = pd.DataFrame({
        "movieId": [1],
        "imdbId": ["0114709"],
        "tmdbId": [862]
    })
    process_links_chunk(sqlite_conn, df)

    result = sqlite_conn.execute("SELECT * FROM links WHERE movieId = 1;").fetchone()
    assert result == (1, "0114709", 862)

