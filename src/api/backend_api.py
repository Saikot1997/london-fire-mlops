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

from src.models import train_als, recommend_als
from src.models import train_knn, recommend_knn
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
    query = sql_text("""
        INSERT INTO ratings (userId, movieId, rating, timestamp)
        VALUES (:user_id, :movie_id, :rating, :timestamp)
        ON CONFLICT (userId, movieId) DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp
    """)
    await conn.execute(query, {
        "user_id": user_id,
        "movie_id": payload.movie_id,
        "rating": payload.rating,
        "timestamp": int(time.time())
    })
    return {"status": "success", "message": "Rating stored successfully"}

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

@app.post("/als/train", tags=["Model: Alternating Least Squares (Implicit Package)"])
def als_trigger_training():
    train_als.train_als()
    return {"status": "retrained"}

@app.get("/als/recommend/{user_id}", response_model=List[int], tags=["Model: Alternating Least Squares (Implicit Package)"])
def als_user_recommendations(user_id: int, n: int = Query(5)):
    return recommend_als.recommend_als(user_id=user_id, n_movies=n)

@app.post("/knn/train", tags=["Model: KNNWithMeans (Scikit-Surprise)"])
def knn_trigger_training():
    train_knn.train_knn()
    return {"status": "retrained"}

@app.get("/knn/recommend/{user_id}", response_model=List[int], tags=["Model: KNNWithMeans (Scikit-Surprise)"])
def knn_user_recommendations(user_id: int, n: int = Query(5)):
    return recommend_knn.recommend_knn(user_id=user_id, n_movies=n)

@app.post("/svd/train", tags=["Model: Singular Value Decomposition (Scikit-Surprise)"])
def svd_trigger_training():
    train_svd.train_svd()
    return {"status": "retrained"}

@app.get("/svd/recommend/{user_id}", response_model=List[int], tags=["Model: Singular Value Decomposition (Scikit-Surprise)"])
def svd_user_recommendations(user_id: int, n: int = Query(5)):
    return recommend_svd.recommend_svd(user_id=user_id, n_movies=n)

@app.post("/tfidf/train", tags=["Model: TF-IDF Vectorizer (Scikit-learn)"])
def tfidf_trigger_training():
    train_tfidf.train_tfidf()
    return {"status": "retrained"}

@app.get("/tfidf/recommend/{user_id}", response_model=List[int], tags=["Model: TF-IDF Vectorizer (Scikit-learn)"])
def tfidf_user_recommendations(user_id: int, n: int = Query(5)):
    return recommend_tfidf.recommend_tfidf(user_id=user_id, n_movies=n)

@app.post("/hybrid/train", tags=["Hybrid Model: SVD + TF-IDF Vectorizer"])
def hybrid_trigger_training():
    train_hybrid.train_hybrid()
    return {"status": "retrained"}

@app.get("/hybrid/recommend/{user_id}", response_model=List[int], tags=["Hybrid Model: SVD + TF-IDF Vectorizer"])
def hybrid_user_recommendations(user_id: int, n: int = Query(5)):
    return recommend_hybrid.hybrid_recommend(user_id=user_id, n_movies=n)
