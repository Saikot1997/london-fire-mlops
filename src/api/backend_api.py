from fastapi import FastAPI, HTTPException, Depends, status, Request, Query
from pydantic import BaseModel, Field
from typing import List, Annotated
from sqlalchemy import create_engine, Connection
from sqlalchemy.sql import text as sql_text
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
from typing import Optional
import pandas as pd
import bcrypt
import jwt
import os
import time

from src.models import predict_cf, train_cf

# --- Environment & App Setup ---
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

def get_engine():
    return create_engine(f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}")

def get_db_conn():
    engine = get_engine()
    with engine.begin() as conn:
        yield conn

app = FastAPI(title="Movie Recommender API", version="1.0")

# --- Models ---
class UserRegister(BaseModel):
    username: str
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class RatingIn(BaseModel):
    movie_id: Annotated[int, Field(strict=True, gt=0)]
    rating: Annotated[int, Field(strict=True, ge=1, le=5)]

class TokenResponse(BaseModel):
    user_id: int
    token: str

# --- Utility Functions ---
def create_jwt_token(user_id: Optional[int] = None, expiration_time: timedelta = timedelta(hours=1)) -> str:
    expiration = datetime.now(timezone.utc) + expiration_time
    payload = {"sub": str(user_id), "exp": expiration}
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)

def get_user_from_token(request: Request) -> int:
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing or invalid token")

    token = auth_header.split(" ")[1]
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return int(payload.get("sub"))
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

def check_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode(), hashed_password.encode())

# --- Routes ---
@app.post("/auth/register", response_model=TokenResponse, summary="Register a new user", tags=["Authentication"])
def register_user(user: UserRegister, conn: Connection = Depends(get_db_conn)):
    result = conn.execute(sql_text("SELECT 1 FROM users WHERE username = :username"), {"username": user.username}).fetchone()
    if result:
        raise HTTPException(status_code=409, detail="Username already exists")

    hashed_pw = hash_password(user.password)
    user_id = conn.execute(sql_text("""
        INSERT INTO users (username, password) VALUES (:username, :password) RETURNING userid
    """), {"username": user.username, "password": hashed_pw}).scalar()

    return {"user_id": user_id, "token": create_jwt_token(user_id)}

@app.post("/auth/login", response_model=TokenResponse, summary="Login a user", tags=["Authentication"])
def login_user(user: UserLogin, conn: Connection = Depends(get_db_conn)):
    row = conn.execute(sql_text("SELECT userid, password FROM users WHERE username = :username"), {"username": user.username}).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="User not found")
    user_id, stored_hash = row
    if not check_password(user.password, stored_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"user_id": user_id, "token": create_jwt_token(user_id)}

@app.get("/movie_details", tags=["Movies"])
def movies_info(movie_ids: List[int] = Query(...), conn: Connection = Depends(get_db_conn)):
    df = pd.read_sql(sql_text("""
        SELECT m.movieid, m.title, m.year, l.tmdbid
        FROM movies m JOIN links l ON m.movieid = l.movieid
        WHERE m.movieid IN :movie_ids
    """), conn, params={"movie_ids": tuple(movie_ids)})
    return df.to_dict(orient="records")

@app.get("/movies", tags=["Movies"])
def get_movies(n: int = 1000, conn: Connection = Depends(get_db_conn)):
    df = pd.read_sql("""
        SELECT m.movieid, m.title, m.year, l.tmdbid
        FROM movies m JOIN links l ON m.movieid = l.movieid
        WHERE l.tmdbid IS NOT NULL
        LIMIT %s;
    """, conn, params=(n,)).dropna()
    return df.to_dict(orient="records")

@app.post("/update_rating", tags=["Ratings"])
def update_rating(payload: RatingIn, user_id: int = Depends(get_user_from_token), conn: Connection = Depends(get_db_conn)):
    query = sql_text("""
        INSERT INTO ratings (userId, movieId, rating, timestamp)
        VALUES (:user_id, :movie_id, :rating, :timestamp)
        ON CONFLICT (userId, movieId) DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp
    """)
    conn.execute(query, {
        "user_id": user_id,
        "movie_id": payload.movie_id,
        "rating": payload.rating,
        "timestamp": int(time.time())
    })
    return {"status": "success", "message": "Rating stored successfully"}

@app.get("/all_user_ratings", tags=["Ratings"])
def get_user_ratings(userid: int = Depends(get_user_from_token)):
    df = pd.read_sql("""
        SELECT m.title, m.year, r.rating, r.timestamp, m.movieid
        FROM ratings r JOIN movies m ON r.movieid = m.movieid
        WHERE r.userid = %s
    """, get_engine(), params=(userid,))
    return df.to_dict(orient="records")

@app.get("/get_user_rating", tags=["Ratings"])
def get_user_movie_rating(movie_id: int = Query(...), user_id: int = Depends(get_user_from_token), conn: Connection = Depends(get_db_conn)):
    result = conn.execute(sql_text("SELECT rating FROM ratings WHERE userid = :user_id AND movieid = :movie_id"), {
        "user_id": user_id, "movie_id": movie_id
    }).fetchone()
    return {"rating": result[0]} if result else {"rating": None}

@app.get("/search_movies", response_model=List[dict], tags=["Movies"])
def search_movies(query: str = Query(..., min_length=1), user_id: int = Depends(get_user_from_token), conn: Connection = Depends(get_db_conn)):
    df = pd.read_sql("""
        SELECT m.movieid, m.title, m.year, l.tmdbid
        FROM movies m JOIN links l ON m.movieid = l.movieid
        WHERE LOWER(m.title) LIKE %s AND l.tmdbid IS NOT NULL
        LIMIT 5;
    """, conn, params=(f"%{query.lower()}%",))
    return df.to_dict(orient="records")

@app.get("/recommend_als/{user_id}", response_model=List[int], tags=["Recommendations"])
def recommend_als(user_id: int, n: int = Query(5)):
    return predict_cf.recommend_als(user_id=user_id, n_movies=n)

@app.post("/train_cf", tags=["Recommendations"])
def trigger_train():
    train_cf.train_cf()
    return {"status": "retrained"}

@app.get("/health", tags=["Utility"])
def health_check():
    return {"status": "ok"}

@app.get("/", tags=["Utility"])
def root():
    return {"message": "Welcome to the Movie Recommender API. Use /docs for API documentation."}
