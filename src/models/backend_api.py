# backend_api.py

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import bcrypt
import psycopg2
import os
import pickle
import time
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pandas as pd
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from src.models import predict_cf
from src.models import train_cf
from fastapi import FastAPI, Query
import bcrypt
from fastapi import APIRouter, HTTPException
from psycopg2.errors import UniqueViolation
from psycopg2 import IntegrityError
from pydantic import BaseModel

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
    
def get_engine():
    return create_engine(f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}")

def connect_engine():
    return get_engine().connect()

app = FastAPI()
# app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class Rating(BaseModel):
    user_id: int
    movie_id: int
    rating: float

class UserRegister(BaseModel):
    username: str
    password: str

class UserLogin(BaseModel):
    username: str
    password: str
    
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode()

def check_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

@app.post("/auth/register")
def register_user(user: UserRegister):
    with connect_db() as conn:
        with conn.cursor() as cur:
            # Manually check if username already exists
            cur.execute("SELECT 1 FROM users WHERE username = %s", (user.username,))
            if cur.fetchone():
                raise HTTPException(status_code=409, detail="Username already exists")

            # Proceed with registration
            hashed_pw = hash_password(user.password)
            cur.execute("""
                INSERT INTO users (username, password)
                VALUES (%s, %s)
                RETURNING userid
            """, (user.username, hashed_pw))
            user_id = cur.fetchone()[0]

    return {"user_id": user_id}

@app.post("/auth/login")
def login_user(user: UserLogin):
    if not user.username or not user.password:
        raise HTTPException(status_code=400, detail="Username and password are required")
    conn = connect_db()
    with conn.cursor() as cur:
        cur.execute("SELECT userid, password FROM users WHERE username = %s", (user.username,))
        result = cur.fetchone()
        if not result:
            raise HTTPException(status_code=401, detail="User not found")
        
        user_id, stored_hash = result
        if not check_password(user.password, stored_hash):
            raise HTTPException(status_code=401, detail="Invalid credentials")
        
        return {"user_id": user_id}

# @app.post("/auth/user_exists")    
# def user_exists(username: str) -> bool:
#     with connect_db() as conn:
#         with conn.cursor() as cur:
#             cur.execute("SELECT 1 FROM users WHERE username = %s", (username,))
#             return cur.fetchone() is not None

# @app.post("/auth/login")
# def login(auth: UserAuth):
#     engine = get_engine()
#     with engine.connect() as conn:
#         result = conn.execute(text("SELECT userid, password FROM users WHERE username = :username"), {"username": auth.username}).first()
#         if result and bcrypt.checkpw(auth.password.encode("utf-8"), result[1].encode("utf-8")):
#             return {"user_id": result[0]}
#         else:
#             raise HTTPException(status_code=401, detail="Invalid credentials")

@app.get("/movie_details/")
def movies_info(movie_ids: List[int] = Query(...)):
    movie_ids = [int(mid) for mid in movie_ids]
    with connect_engine() as conn:
        query = """
            SELECT m.movieid, m.title, m.year, l.tmdbid
            FROM movies m
            JOIN links l ON m.movieid = l.movieid
            WHERE m.movieid = ANY(%s)
        """
        df = pd.read_sql(query, get_engine(), params=(movie_ids,))
        return df.to_dict(orient="records")

@app.get("/movies")
def get_movies(n: int = 1000):
    with connect_engine() as conn:
        query = """
            SELECT m.movieid, m.title, m.year, l.tmdbid
            FROM movies m
            JOIN links l ON m.movieid = l.movieid
            WHERE l.tmdbid IS NOT NULL
            LIMIT %s;
        """
        df = pd.read_sql(query, conn, params=(n,))
        df = df.dropna()
        return df.to_dict(orient="records")

# @app.post("/ratings")
# def insert_rating(rating: Rating):
#     engine = get_engine()
#     ts = int(time.time())
#     with engine.begin() as conn:
#         conn.execute(text("""
#             INSERT INTO ratings (userid, movieid, rating, timestamp)
#             VALUES (:uid, :mid, :r, :ts)
#             ON CONFLICT (userid, movieid)
#             DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp
#         """), {"uid": rating.user_id, "mid": rating.movie_id, "r": rating.rating, "ts": ts})
#     return {"status": "success"}

# @app.get("/ratings/{user_id}")
# def get_user_ratings(user_id: int):
#     engine = get_engine()
#     df = pd.read_sql("SELECT movieid, rating FROM ratings WHERE userid = %s", engine, params=[user_id])
#     return df.to_dict(orient="records")

@app.get("/recommend_als/{user_id}", response_model=List[int])
def recommend_als(user_id: int, n: int = Query(5, description="Number of movies to recommend")):
    """
    Recommend movies for a user using ALS model.
    """
    return predict_cf.recommend_als(user_id=user_id, n_movies=n)

@app.post("/train_cf")
def trigger_train():
    train_cf.train_cf()
    return {"status": "retrained"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/")
def root():
    return {"message": "Welcome to the Movie Recommender API. Use /docs for API documentation."}