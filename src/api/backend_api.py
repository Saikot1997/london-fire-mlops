from fastapi import FastAPI, HTTPException, Depends, status, Request, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Annotated
from sqlalchemy.ext.asyncio import create_async_engine, AsyncConnection
from sqlalchemy.sql import text as sql_text
from dotenv import load_dotenv
from datetime import datetime, timedelta
import bcrypt
import jwt
import os
import time
import threading
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram, Gauge

from src.models import train_svd, recommend_svd
from src.models import train_tfidf, recommend_tfidf
from src.models import train_hybrid, recommend_hybrid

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

def get_async_engine():
    return create_async_engine(f"postgresql+asyncpg://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}")

async def get_db_conn():
    engine = get_async_engine()
    async with engine.begin() as conn:
        yield conn

app = FastAPI(title="Movie Recommender API", version="1.0")

# --- Prometheus Metrics Setup ---
# Initialize Prometheus instrumentator with comprehensive settings
instrumentator = Instrumentator(
    should_group_status_codes=False,
    should_ignore_untemplated=True,
    should_respect_env_var=False,  # Disable env var check to always enable metrics
    should_instrument_requests_inprogress=True,
    excluded_handlers=["/docs", "/openapi.json", "/redoc", "/favicon.ico"],
    inprogress_name="movie_api_inprogress",
    inprogress_labels=True,
)

# Custom metrics for movie recommendation system
recommendation_requests_total = Counter(
    'movie_recommendation_requests_total',
    'Total number of movie recommendation requests',
    ['user_id', 'algorithm', 'status']
)

recommendation_duration_seconds = Histogram(
    'movie_recommendation_duration_seconds',
    'Time spent generating movie recommendations',
    ['algorithm'],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

user_ratings_total = Counter(
    'user_ratings_total',
    'Total number of user ratings submitted',
    ['rating_value']
)

model_training_duration_seconds = Histogram(
    'model_training_duration_seconds',
    'Time spent training recommendation models',
    ['model_type'],
    buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.5, 10.0, 15.0]
)

# Add training locks - one per model type
training_locks = {
    "svd": threading.Lock(),
    "tfidf": threading.Lock(),
    "hybrid": threading.Lock()
}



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


def create_jwt_token(user_id: int, expiration_time: timedelta = timedelta(hours=1)) -> str:
    expiration = datetime.utcnow() + expiration_time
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
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def check_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))


# --- Routes ---
@app.get("/", tags=["Utility"])
def root():
    return {"message": "Welcome to the Movie Recommender API. Use /docs for API documentation."}

@app.get("/health", tags=["Utility"])
def health_check():
    return {"status": "ok"}

@app.get("/favicon.ico", tags=["Utility"])
async def favicon():
    return FileResponse("static/favicon.ico")

@app.post("/auth/register", response_model=TokenResponse, summary="Register a new user", tags=["Authentication"])
async def register_user(user: UserRegister, conn: AsyncConnection = Depends(get_db_conn)):
    if not user.username or not user.username.strip():
        raise HTTPException(status_code=400, detail="Username cannot be empty")
    if not user.password or not user.password.strip():
        raise HTTPException(status_code=400, detail="Password cannot be empty")

    result = await conn.execute(sql_text("SELECT 1 FROM users WHERE username = :username"), {"username": user.username})
    if result.fetchone():
        raise HTTPException(status_code=409, detail="Username already exists")

    hashed_pw = hash_password(user.password)
    result = await conn.execute(sql_text("""
        INSERT INTO users (username, password) VALUES (:username, :password) RETURNING userid
    """), {"username": user.username, "password": hashed_pw})
    user_id = result.scalar()
    if user_id is None:
        raise HTTPException(status_code=500, detail="Failed to create user")

    return {"user_id": user_id, "token": create_jwt_token(user_id)}

@app.post("/auth/login", response_model=TokenResponse, summary="Login a user", tags=["Authentication"])
async def login_user(user: UserLogin, conn: AsyncConnection = Depends(get_db_conn)):
    result = await conn.execute(sql_text("SELECT userid, password FROM users WHERE username = :username"), {"username": user.username})
    row = result.fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="User not found")
    user_id, stored_hash = row
    if not check_password(user.password, stored_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"user_id": user_id, "token": create_jwt_token(user_id)}

@app.get("/movies/details", tags=["Movies"])
async def get_movie_details_by_id(movie_ids: List[int] = Query(...), conn: AsyncConnection = Depends(get_db_conn)):
    query = sql_text("""
        SELECT m.movieid, m.title, m.year, l.tmdbid
        FROM movies m JOIN links l ON m.movieid = l.movieid
        WHERE m.movieid = ANY(:movie_ids)
    """)
    result = await conn.execute(query, {"movie_ids": movie_ids})
    records = result.fetchall()
    return [row._mapping for row in records]

@app.get("/movies/list", tags=["Movies"])
async def get_list_of_movies(
    n: int = Query(1000, ge=0),  # <-- Add ge=0 for validation
    conn: AsyncConnection = Depends(get_db_conn)
):
    query = sql_text("""
        SELECT m.movieid, m.title, m.year, l.tmdbid
        FROM movies m JOIN links l ON m.movieid = l.movieid
        WHERE l.tmdbid IS NOT NULL
        LIMIT :n
    """)
    result = await conn.execute(query, {"n": n})
    records = result.fetchall()
    return [row._mapping for row in records]

@app.get("/movies/search", response_model=List[dict], tags=["Movies"])
async def search_movies_by_title(query: str = Query(..., min_length=1), user_id: int = Depends(get_user_from_token), conn: AsyncConnection = Depends(get_db_conn)):
    sql = sql_text("""
        SELECT m.movieid, m.title, m.year, l.tmdbid
        FROM movies m JOIN links l ON m.movieid = l.movieid
        WHERE LOWER(m.title) LIKE :query AND l.tmdbid IS NOT NULL
        LIMIT 5;
    """)
    result = await conn.execute(sql, {"query": f"%{query.lower()}%"})
    records = result.fetchall()
    return [row._mapping for row in records]


@app.post("/ratings/update", tags=["Ratings"])
async def update_user_rating(payload: RatingIn, user_id: int = Depends(get_user_from_token), conn: AsyncConnection = Depends(get_db_conn)):
    # Increment rating counter
    user_ratings_total.labels(rating_value=str(payload.rating)).inc()

    query = sql_text("""
        INSERT INTO ratings (userId, movieId, rating, timestamp)
        VALUES (:user_id, :movie_id, :rating, :timestamp)
        ON CONFLICT (userId, movieId) DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp
    """)
    try:
        await conn.execute(query, {
            "user_id": user_id,
            "movie_id": payload.movie_id,
            "rating": payload.rating,
            "timestamp": int(time.time())
        })
        return {"status": "success", "message": "Rating stored successfully"}
    except Exception as e:
        raise e

@app.get("/ratings/user_all", tags=["Ratings"])
async def get_all_user_ratings(user_id: int = Depends(get_user_from_token), conn: AsyncConnection = Depends(get_db_conn)):
    query = sql_text("""
        SELECT m.title, m.year, r.rating, r.timestamp, m.movieid
        FROM ratings r
        JOIN movies m ON r.movieid = m.movieid
        WHERE r.userid = :user_id
    """)
    result = await conn.execute(query, {"user_id": user_id})
    records = result.fetchall()
    return [row._mapping for row in records]

@app.get("/ratings/user", tags=["Ratings"])
async def get_user_rating_by_movie_id(movie_id: int = Query(...), user_id: int = Depends(get_user_from_token), conn: AsyncConnection = Depends(get_db_conn)):
    result = await conn.execute(sql_text("SELECT rating FROM ratings WHERE userid = :user_id AND movieid = :movie_id"), {
        "user_id": user_id, "movie_id": movie_id
    })
    row = result.fetchone()
    return {"rating": row[0]} if row else {"rating": None}

@app.post("/svd/train", tags=["Model: Singular Value Decomposition (Scikit-Surprise)"])
def svd_trigger_training():
    if not training_locks["svd"].acquire(blocking=False):
        raise HTTPException(status_code=409, detail="SVD training already in progress")
    
    try:
        with model_training_duration_seconds.labels(model_type="svd").time():
            train_svd.train_svd()
        return {"status": "retrained"}
    finally:
        training_locks["svd"].release()


@app.get("/svd/recommend/{user_id}", response_model=List[int], tags=["Model: Singular Value Decomposition (Scikit-Surprise)"])
def svd_user_recommendations(user_id: int, n: int = Query(5)):
    start_time = time.time()
    try:
        recommendations = recommend_svd.recommend_svd(user_id=user_id, n_movies=n)
        recommendation_requests_total.labels(user_id=str(user_id), algorithm="svd", status="success").inc()
        recommendation_duration_seconds.labels(algorithm="svd").observe(time.time() - start_time)
        return recommendations
    except Exception as e:
        recommendation_requests_total.labels(user_id=str(user_id), algorithm="svd", status="error").inc()
        raise e


@app.post("/tfidf/train", tags=["Model: TF-IDF Vectorizer (Scikit-learn)"])
def tfidf_trigger_training():
    if not training_locks["tfidf"].acquire(blocking=False):
        raise HTTPException(status_code=409, detail="TF-IDF training already in progress")
    
    try:
        with model_training_duration_seconds.labels(model_type="tfidf").time():
            train_tfidf.train_tfidf()
        return {"status": "retrained"}
    finally:
        training_locks["tfidf"].release()


@app.get("/tfidf/recommend/{user_id}", response_model=List[int], tags=["Model: TF-IDF Vectorizer (Scikit-learn)"])
def tfidf_user_recommendations(user_id: int, n: int = Query(5)):
    start_time = time.time()
    try:
        recommendations = recommend_tfidf.recommend_tfidf(user_id=user_id, n_movies=n)
        recommendation_requests_total.labels(user_id=str(user_id), algorithm="tfidf", status="success").inc()
        recommendation_duration_seconds.labels(algorithm="tfidf").observe(time.time() - start_time)
        return recommendations
    except Exception as e:
        recommendation_requests_total.labels(user_id=str(user_id), algorithm="tfidf", status="error").inc()
        raise e


@app.post("/hybrid/train", tags=["Hybrid Model: SVD + TF-IDF Vectorizer"])
def hybrid_trigger_training():
    if not training_locks["hybrid"].acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Hybrid training already in progress")
    
    try:
        with model_training_duration_seconds.labels(model_type="hybrid").time():
            train_hybrid.train_hybrid()
        return {"status": "retrained"}
    finally:
        training_locks["hybrid"].release()


@app.get("/hybrid/recommend/{user_id}", response_model=List[int], tags=["Hybrid Model: SVD + TF-IDF Vectorizer"])
def hybrid_user_recommendations(user_id: int, n: int = Query(5)):
    start_time = time.time()
    try:
        recommendations = recommend_hybrid.hybrid_recommend(user_id=user_id, n_movies=n)
        recommendation_requests_total.labels(user_id=str(user_id), algorithm="hybrid", status="success").inc()
        recommendation_duration_seconds.labels(algorithm="hybrid").observe(time.time() - start_time)
        return recommendations
    except Exception as e:
        recommendation_requests_total.labels(user_id=str(user_id), algorithm="hybrid", status="error").inc()
        raise e


# --- Prometheus Setup (must be after all routes are defined, AND before startup events) ---
# Instrument the FastAPI app (applies middleware to existing routes)
instrumentator.instrument(app)
# Expose metrics at /metrics endpoint (registers the /metrics route itself)
# This MUST happen BEFORE the app starts its event loop and processes startup events.
instrumentator.expose(app)

@app.get("/metrics", tags=["Utility"])
async def metrics():
    return await instrumentator._metrics()