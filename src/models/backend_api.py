# backend_api.py

from fastapi import FastAPI, HTTPException, Depends, status, Request
from pydantic import BaseModel
from typing import List
import bcrypt
import psycopg2
import os
import time
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.sql import text as sql_text
import pandas as pd
from src.models import predict_cf
from src.models import train_cf
from fastapi import FastAPI, Query
import bcrypt
from typing import Annotated
from pydantic import BaseModel, Field
import jwt
from datetime import datetime, timedelta

load_dotenv()

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "your_secret_key")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")

DB_CONFIG = dict(
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432))
)

# def connect_db():
#     return psycopg2.connect(**DB_CONFIG)
    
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
    
class RatingIn(BaseModel):
    movie_id: Annotated[int, Field(strict=True, gt=0)]
    rating: Annotated[int, Field(strict=True, ge=1, le=5)]
    
def create_jwt_token(user_id: int | None, expiration_time: timedelta = timedelta(hours=1)):
    expiration = datetime.utcnow() + expiration_time
    payload = {
        "sub": str(user_id),
        "exp": expiration
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return token

def get_user_from_token(request: Request):
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing or invalid token")

    token = auth_header.split(" ")[1]
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        user_id = int(payload.get("sub"))
        return user_id
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode()

def check_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

@app.post("/auth/register")
def register_user(user: UserRegister):
    if not user.username or not user.password:
        raise HTTPException(status_code=400, detail="Username and password are required")
    
    with get_engine().begin() as conn:
        # Check if username already exists
        check_query = sql_text("SELECT 1 FROM users WHERE username = :username")
        result = conn.execute(check_query, {"username": user.username}).fetchone()
        if result:
            raise HTTPException(status_code=409, detail="Username already exists")

        # Proceed with registration
        hashed_pw = hash_password(user.password)
        insert_query = sql_text("""
            INSERT INTO users (username, password)
            VALUES (:username, :password)
            RETURNING userid
        """)
        user_id = conn.execute(insert_query, {
            "username": user.username,
            "password": hashed_pw
        }).scalar()

    return {"user_id": user_id, "token": create_jwt_token(user_id)}

@app.post("/auth/login")
def login_user(user: UserLogin):
    if not user.username or not user.password:
        raise HTTPException(status_code=400, detail="Username and password are required")

    with get_engine().connect() as conn:
        result = conn.execute(
            sql_text("SELECT userid, password FROM users WHERE username = :username"),
            {"username": user.username}
        )
        row = result.fetchone()

        if not row:
            raise HTTPException(status_code=401, detail="User not found")

        user_id, stored_hash = row

        if not check_password(user.password, stored_hash):
            raise HTTPException(status_code=401, detail="Invalid credentials")

        return {"user_id": user_id, "token": create_jwt_token(user_id)}

@app.get("/movie_details/")
def movies_info(movie_ids: List[int] = Query(...)):
    # movie_ids = [int(mid) for mid in movie_ids]
    engine = get_engine()
    with engine.connect() as conn:
        query = sql_text("""
            SELECT m.movieid, m.title, m.year, l.tmdbid
            FROM movies m
            JOIN links l ON m.movieid = l.movieid
            WHERE m.movieid IN :movie_ids
        """)
        df = pd.read_sql(query, engine, params={"movie_ids": tuple(movie_ids)})
        return df.to_dict(orient="records")

@app.get("/movies")
def get_movies(n: int = 1000):
    with get_engine().connect() as conn:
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

@app.post("/update_rating")
def update_rating(payload: RatingIn, user_id: int = Depends(get_user_from_token)):
    timestamp = int(time.time())
    try:
        query = sql_text("""
            INSERT INTO ratings (userId, movieId, rating, timestamp)
            VALUES (:user_id, :movie_id, :rating, :timestamp)
            ON CONFLICT (userId, movieId)
            DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp
        """)
        with get_engine().begin() as conn:
            conn.execute(query, {
                "user_id": user_id,
                "movie_id": payload.movie_id,
                "rating": payload.rating,
                "timestamp": timestamp
            })
        return {"status": "success", "message": "Rating stored successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to store rating: {str(e)}")

@app.get("/all_user_ratings")
def get_user_ratings(userid: int = Depends(get_user_from_token)):
    query = """
        SELECT m.title, m.year, r.rating, r.timestamp, m.movieid
        FROM ratings r
        JOIN movies m ON r.movieid = m.movieid
        JOIN users u ON r.userid = u.userid
        WHERE u.userid = %s
    """
    df = pd.read_sql(query, get_engine(), params=(userid,))
    return df.to_dict(orient="records")

@app.get("/get_user_rating")
def get_user_movie_rating(
    movie_id: int = Query(..., description="Movie ID"),
    user_id: int = Depends(get_user_from_token)
):
    try:
        query = sql_text("""
            SELECT rating FROM ratings
            WHERE userid = :user_id AND movieid = :movie_id
        """)

        with get_engine().connect() as conn:
            result = conn.execute(query, {
                "user_id": user_id,
                "movie_id": movie_id
            }).fetchone()

        return {"rating": result[0]} if result else {"rating": None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch rating: {str(e)}")

@app.get("/search_movies", response_model=List[dict])
def search_movies(
    query: str = Query(..., min_length=1, description="Partial movie title to search for"),
    user_id: int = Depends(get_user_from_token)
):
    try:
        with get_engine().connect() as conn:
            sql = """
                SELECT m.movieid, m.title, m.year, l.tmdbid
                FROM movies m
                JOIN links l ON m.movieid = l.movieid
                WHERE LOWER(m.title) LIKE %s AND l.tmdbid IS NOT NULL
                LIMIT 5;
            """
            df = pd.read_sql(sql, conn, params=(f"%{query.lower()}%",))
            return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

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


