# streamlit_app.py

import streamlit as st
import pandas as pd
import random
import requests
import psycopg2
from psycopg2.extras import execute_values
import os
from dotenv import load_dotenv
from psycopg2 import IntegrityError, errorcodes
import bcrypt
import time
from sqlalchemy import create_engine
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.models.predict_cf import recommend_als
from src.models.predict_svd import recommend_svd
from src.models.train_cf import train_cf

# ========== Load Environment Variables ==========
load_dotenv()

# ========== Streamlit Config ==========
st.set_page_config(page_title="Movie Recommender", layout="wide")
N_MOVIES_VOTE = 5
N_ROWS_RECOMMEND = 2
N_COLS_RECOMMEND = 5  # Total recommendations = N_ROWS_RECOMMEND * N_COLS_RECOMMEND
N_MOVIES_POOL = 9000  # Total movies to load into the pool

# ========== Load Environment Vars ==========
DB_CONFIG = dict(
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432))
)

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
API_BASE_URL = os.getenv("API_URL", "http://localhost:8000")

# ========== DB ==========
def connect_db():
    return psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5432))
    )

def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}"
    )

def login_user(username, password):
    try:
        response = requests.post(
            f"{API_BASE_URL}/auth/login",
            json={"username": login_username, "password": login_password},
            timeout=5
        )
        if response.status_code == 200:
            st.session_state.logged_in = True
            st.session_state.username = login_username
            st.session_state.userid = response.json()["user_id"]
            st.success(f"Welcome back, {login_username}!")
            refresh_recommendations()
            st.rerun()
        else:
            error_msg = response.json().get("detail", "Login failed.")
            st.error(f"Login failed: {error_msg}")
    except requests.exceptions.RequestException as e:
        st.error(f"Error communicating with login service: {e}")

def register_user(reg_username, reg_pw1, reg_pw2):
    if not reg_username or not reg_pw1:
        st.error("Username and password cannot be empty.")
    elif reg_pw1 != reg_pw2:
        st.error("Passwords do not match.")
    else:
        try:
            response = requests.post(
                f"{API_BASE_URL}/auth/register",
                json={"username": reg_username, "password": reg_pw1},
                timeout=5
            )
            if response.status_code == 200:
                st.session_state.logged_in = True
                st.session_state.username = reg_username
                st.session_state.userid = response.json()["user_id"]
                st.success(f"Welcome, {reg_username}!")
                refresh_recommendations()
                st.rerun()
            elif response.status_code == 409:
                st.error("Username already exists.")
            else:
                error_msg = response.json().get("detail", "Registration failed.")
                st.error(error_msg)
        except requests.exceptions.RequestException as e:
            st.error(f"Error communicating with registration service: {e}")
                
@st.cache_data
def get_movies_pool(n=N_MOVIES_POOL):
    res = requests.get(f"{API_BASE_URL}/movies?n={n}")
    return res.json() if res.ok else []
    
@st.cache_data(show_spinner=False)
def get_tmdb_movie_info(tmdb_id):
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    params = {"api_key": TMDB_API_KEY}
    
    try:
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        data = response.json()
        
        poster_path = data.get("poster_path")
        vote_average = data.get("vote_average")
        vote_count = data.get("vote_count")

        return {
            "poster_url": f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None,
            "vote_average": vote_average,
            "vote_count": vote_count
        }
    except Exception as e:
        # Optional: log or display an error once
        # st.warning("TMDb API request failed.")
        return {
            "poster_url": None,
            "vote_average": None,
            "vote_count": None
        }

# def user_exists(username: str) -> bool:
#     with connect_db() as conn:
#         with conn.cursor() as cur:
#             cur.execute("SELECT 1 FROM users WHERE username = %s", (username,))
#             return cur.fetchone() is not None

# def check_password(username: str, password: str) -> bool:
#     conn = connect_db()
#     with conn.cursor() as cur:
#         cur.execute("SELECT userid, password FROM users WHERE username = %s", (username,))
#         result = cur.fetchone()
#         if result is None:
#             return False
#         userid, stored_hash = result
#         if bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8")):
#             st.session_state.userid = userid
#             return True
#         return False

# def register_user(username: str, password: str) -> bool:
#     try:
#         hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
#         conn = connect_db()
#         with conn:
#             with conn.cursor() as cur:
#                 cur.execute("""
#                     INSERT INTO users (username, password)
#                     VALUES (%s, %s)
#                 """, (username, hashed.decode("utf-8")))
#                 cur.execute("SELECT userid FROM users WHERE username = %s", (username,))
#                 st.session_state.userid = cur.fetchone()[0]
#         return True
#     except IntegrityError as e:
#         if e.pgcode == errorcodes.UNIQUE_VIOLATION:
#             st.error("Username already exists.")
#         else:
#             st.error(f"Database integrity error: {e}")
#         return False
#     except Exception as e:
#         st.error(f"Unexpected error: {e}")
#         return False

def insert_rating(user_id: int, movie_id: int, rating: float):
    timestamp = int(time.time())
    conn = connect_db()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO ratings (userId, movieId, rating, timestamp)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (userId, movieId)
                    DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp
                """, (user_id, movie_id, rating, timestamp))
    except Exception as e:
        st.error(f"Failed to store rating: {e}")

def delete_rating(userid, movieid):
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM ratings WHERE userid = %s AND movieid = %s", (userid, movieid))
        conn.commit()
    st.rerun()

def handle_rating_change(movie_id, rating, idx):
    st.session_state.ratings[movie_id] = rating

    if "userid" in st.session_state:
        insert_rating(
            user_id=st.session_state.userid,
            movie_id=movie_id,
            rating=rating
        )

    # Replace movie logic
    rated_ids = set(st.session_state.ratings.keys())
    already_shown_ids = {m["movieid"] for m in st.session_state.movie_choices}
    excluded_ids = rated_ids.union(already_shown_ids)
    fresh_pool = [m for m in st.session_state.movie_pool if m["movieid"] not in excluded_ids]

    if fresh_pool:
        st.session_state.movie_choices[idx] = random.choice(fresh_pool)

    st.rerun()

def fetch_recommendations(user_id, n):
    res = requests.get(f"{API_BASE_URL}/recommend_als/{user_id}?n={n}")
    return res.json() if res.ok else []

def refresh_recommendations():
    if "userid" in st.session_state:
        st.session_state.recommendations = fetch_recommendations(st.session_state.userid, N_ROWS_RECOMMEND*N_COLS_RECOMMEND)
        # svd_recommendations = recommend_svd(st.session_state.userid, N_ROWS_RECOMMEND*N_COLS_RECOMMEND)
        # st.session_state.recommendations = [mid for mid,_ in svd_recommendations]
            
def reset_search():
    st.session_state["search_query"] = ""
    
def get_user_rating(user_id, movie_id):
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT rating FROM ratings WHERE userid = %s AND movieid = %s",
                (user_id, movie_id)
            )
            result = cur.fetchone()
            return result[0] if result else None

def display_user_ratings():
    st.markdown("---")
    st.subheader("📊 All Your Ratings")

    with connect_db() as conn:
        query = f"""
            SELECT m.title, m.year, r.rating, r.timestamp, m.movieid
            FROM ratings r
            JOIN movies m ON r.movieid = m.movieid
            JOIN users u ON r.userid = u.userid
            WHERE u.userid = {st.session_state.userid}
        """
        df_all_ratings = pd.read_sql(query, get_engine())

    if not df_all_ratings.empty:
        df_all_ratings.columns = [col.lower() for col in df_all_ratings.columns]
        df_all_ratings["timestamp"] = pd.to_datetime(df_all_ratings["timestamp"], unit="s")
        df_all_ratings["year"] = df_all_ratings["year"].astype(int).astype(str)  # Fix year formatting
        
        # Adjust column widths using column configuration in st.dataframe
        column_config = {
            "title": st.column_config.Column("Title", width="large"),
            "year": st.column_config.Column("Year", width="small"),
            "rating": st.column_config.Column("Rating", width="small"),
            "timestamp": st.column_config.Column("Timestamp", width="medium")
        }

        st.dataframe(
            df_all_ratings[["title", "year", "rating", "timestamp"]].sort_values(by="timestamp", ascending=False),
            use_container_width=True,
            hide_index=True,
            column_config=column_config
        )
    else:
        st.info("You haven't rated any movies yet.")
    

def display_movie_card(movie: dict, idx: int | None = None, allow_rating: bool = True, is_recommendation: bool = False):
    """
    Display a single movie card with poster, title, TMDb rating, and user rating feedback.
    Optionally allows user feedback.
    """
    tmdb_info = get_tmdb_movie_info(movie["tmdbid"])
    poster_url = tmdb_info.get("poster_url")
    rating_val = tmdb_info.get("vote_average")

    # Title
    st.markdown(
        f"<div style='height: 80px; overflow: hidden; font-weight: bold'>{movie['title']} ({movie['year']})</div>",
        unsafe_allow_html=True
    )

    # Poster
    if poster_url:
        st.image(poster_url, use_container_width=True)
    else:
        st.image("https://via.placeholder.com/300x450?text=No+Image", use_container_width=True)

    # TMDb rating
    if rating_val is not None:
        st.markdown(f"TMDb Rating: ⭐ {rating_val:.1f}/10")

    if allow_rating:
        movieid = movie["movieid"]
        current_rating = get_user_rating(st.session_state.userid, movieid)

        # Display user's existing rating
        if current_rating:
            st.markdown(f"Your Rating: 🌟 {current_rating}/5")

        # Feedback stars
        feedback_key = f"{'rec' if is_recommendation else 'vote'}_fb_{movie['movieid']}_{idx}"
        feedback = st.feedback("stars", key=feedback_key)
        rating = feedback + 1 if feedback is not None else None

        if (rating is not None) and (rating != current_rating):
            st.session_state.ratings[movie["movieid"]] = rating
            insert_rating(
                user_id=st.session_state.userid,
                movie_id=movie["movieid"],
                rating=rating
            )
            
            # Always refresh recommendations on rating change
            refresh_recommendations()

            if not is_recommendation and idx is not None:
                # Replace movie in voting area
                rated_ids = set(st.session_state.ratings.keys())
                already_shown_ids = {m["movieid"] for m in st.session_state.movie_choices}
                excluded_ids = rated_ids.union(already_shown_ids)
                fresh_pool = [m for m in st.session_state.movie_pool if m["movieid"] not in excluded_ids]

                if fresh_pool:
                    st.session_state.movie_choices[idx] = random.choice(fresh_pool)

            st.rerun()


# ========== Session State ==========
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "ratings" not in st.session_state:
    st.session_state.ratings = {}
if "movie_pool" not in st.session_state:
    st.session_state.movie_pool = get_movies_pool(n=N_MOVIES_POOL)
if "movie_choices" not in st.session_state:
    st.session_state.movie_choices = random.sample(st.session_state.movie_pool, k=N_MOVIES_VOTE)
if "recommendations" not in st.session_state:
    st.session_state.recommendations = []
    
# ========== Login ==========
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🎬 MovieLens Recommender - Login or Register")
    login_tab, register_tab = st.tabs(["🔐 Login", "📝 Register"])

    with login_tab:
        login_username = st.text_input("Username", key="login_username")
        login_password = st.text_input("Password", type="password", key="login_password")
        if st.button("Login"):
            login_user(login_username, login_password)

    with register_tab:
        reg_username = st.text_input("Choose a username", key="reg_username")
        reg_pw1 = st.text_input("Password", type="password", key="reg_pw1")
        reg_pw2 = st.text_input("Confirm password", type="password", key="reg_pw2")
        if st.button("Register"):
            register_user(reg_username, reg_pw1, reg_pw2)
            # if user_exists(reg_username):
            #     st.error("Username already exists.")
            # elif reg_pw1 != reg_pw2:
            #     st.error("Passwords do not match.")
            # elif not reg_username or not reg_pw1:
            #     st.error("Username and password cannot be empty.")
            # else:
            #     if register_user(reg_username, reg_pw1):
            #         st.session_state.logged_in = True
            #         st.session_state.username = reg_username
            #         st.success(f"Welcome, {reg_username}!")
            #         refresh_recommendations()
            #         st.rerun()

    st.stop()  # prevent the rest of the app from running
else:
    st.sidebar.success(f"Logged in as {st.session_state.username}")
    if st.sidebar.button("🚪 Logout"):
        for key in ["logged_in", "username", "userid", "ratings", "movie_choices"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.title("🍿 Rate Some Movies")

    search_query = st.text_input("🔍 Search for a movie:", key="search_query")
    if search_query:
        with connect_db() as conn:
            query = """
                SELECT m.movieid, m.title, m.year, l.tmdbid
                FROM movies m
                JOIN links l ON m.movieid = l.movieid
                WHERE LOWER(m.title) LIKE %s AND l.tmdbid IS NOT NULL
                LIMIT 5;
            """
            df_search_results = pd.read_sql(query, get_engine(), params=(f"%{search_query.lower()}%",))
            search_results = df_search_results.to_dict("records")

        if search_results:
            st.session_state.movie_choices = search_results
        else:
            st.warning("No movies found with that title.")
            st.stop()  # prevent error when trying to display movie cards
    
    if st.button("🔁 Suggest Movies For Rating", on_click=reset_search):
        rated_ids = set(st.session_state.ratings.keys())
        fresh_candidates = [
            m for m in st.session_state.movie_pool if m["movieid"] not in rated_ids
        ]
        st.session_state.movie_choices = random.sample(fresh_candidates, k=N_MOVIES_VOTE)
        st.rerun()

    
    cols = st.columns(N_MOVIES_VOTE)
    for idx, movie in enumerate(st.session_state.movie_choices):
        with cols[idx]:
            display_movie_card(movie, idx=idx, allow_rating=True, is_recommendation=False)



    # Automatically display current ratings table below the movie selection
    display_user_ratings()
    
    st.markdown("---")
    st.subheader("🎯 Recommended for you")
    if st.button("🔄 Update Recommendations"):
        with st.spinner("Retraining model..."):
            requests.post(f"{API_BASE_URL}/train_cf")
            st.success("Model retrained successfully!")
        refresh_recommendations()
    
    # --- Collaborative Filtering Recommendations ---
    if st.session_state.recommendations:

        rec_ids = [int(mid) for mid in st.session_state.recommendations]
        rated_ids = set(st.session_state.ratings.keys())
        rec_ids = [mid for mid in rec_ids if mid not in rated_ids]

        with connect_db() as conn:
            query = """
                SELECT m.movieid, m.title, m.year, l.tmdbid
                FROM movies m
                JOIN links l ON m.movieid = l.movieid
                WHERE m.movieid = ANY(%s)
            """
            df_rec = pd.read_sql(query, get_engine(), params=(rec_ids,))

        for row_start in range(0, len(df_rec), N_COLS_RECOMMEND):
            cols = st.columns(N_COLS_RECOMMEND)
            for idx, (_, movie) in enumerate(df_rec.iloc[row_start:row_start + N_COLS_RECOMMEND].iterrows()):
                with cols[idx]:
                    display_movie_card(movie, idx=idx, allow_rating=True, is_recommendation=True)