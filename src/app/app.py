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

# ========== Load Environment Variables ==========
load_dotenv()

# ========== Streamlit Config ==========
st.set_page_config(page_title="Movie Recommender", layout="wide")
N_MOVIES_VOTE = 5

# ========== Database Config ==========
DB_CONFIG = dict(
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432))
)

# ========== TMDb API ==========
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

# ========== Caching DB + Poster ==========
def connect_db():
    return psycopg2.connect(**DB_CONFIG)

@st.cache_data
def get_movies_with_tmdb_ids(n=1000):
    with connect_db() as conn:
        query = """
            SELECT m.movieid, m.title, m.year, l.tmdbid
            FROM movies m
            JOIN links l ON m.movieid = l.movieid
            WHERE l.tmdbid IS NOT NULL
            LIMIT %s;
        """
        df = pd.read_sql(query, conn, params=(n,))
        return df

@st.cache_data(show_spinner=False)
def get_tmdb_movie_info(tmdb_id):
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    params = {"api_key": TMDB_API_KEY}
    response = requests.get(url, params=params)
    if response.status_code == 200:
        data = response.json()
        return {
            "poster_url": f"https://image.tmdb.org/t/p/w500{data.get('poster_path')}" if data.get("poster_path") else None,
            "vote_average": data.get("vote_average"),
            "vote_count": data.get("vote_count")
        }
    return None

def user_exists(username: str) -> bool:
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM users WHERE username = %s", (username,))
            return cur.fetchone() is not None

def check_password(username: str, password: str) -> bool:
    conn = connect_db()
    with conn.cursor() as cur:
        cur.execute("SELECT userid, password FROM users WHERE username = %s", (username,))
        result = cur.fetchone()
        if result is None:
            return False
        userid, stored_hash = result
        if bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8")):
            st.session_state.userid = userid
            return True
        return False

def register_user(username: str, password: str) -> bool:
    try:
        hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
        conn = connect_db()
        with conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO users (username, password)
                    VALUES (%s, %s)
                """, (username, hashed.decode("utf-8")))
                cur.execute("SELECT userid FROM users WHERE username = %s", (username,))
                st.session_state.userid = cur.fetchone()[0]
        return True
    except IntegrityError as e:
        if e.pgcode == errorcodes.UNIQUE_VIOLATION:
            st.error("Username already exists.")
        else:
            st.error(f"Database integrity error: {e}")
        return False
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return False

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

    rated_ids = set(st.session_state.ratings.keys())
    already_shown_ids = {m["movieid"] for m in st.session_state.movie_choices}
    excluded_ids = rated_ids.union(already_shown_ids)
    fresh_pool = [m for m in st.session_state.movie_pool if m["movieid"] not in excluded_ids]

    if fresh_pool:
        new_movie = random.choice(fresh_pool)
        st.session_state.movie_choices[idx] = new_movie

    st.rerun()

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
        
# ========== Session State ==========
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "ratings" not in st.session_state:
    st.session_state.ratings = {}
if "movie_pool" not in st.session_state:
    st.session_state.movie_pool = get_movies_with_tmdb_ids(n=1000).to_dict("records")
if "movie_choices" not in st.session_state:
    st.session_state.movie_choices = random.sample(st.session_state.movie_pool, k=N_MOVIES_VOTE)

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
            if not user_exists(login_username):
                st.error("User does not exist.")
            elif not check_password(login_username, login_password):
                st.error("Incorrect password.")
            else:
                st.session_state.logged_in = True
                st.session_state.username = login_username
                st.success(f"Welcome back, {login_username}!")
                st.rerun()

    with register_tab:
        reg_username = st.text_input("Choose a username", key="reg_username")
        reg_pw1 = st.text_input("Password", type="password", key="reg_pw1")
        reg_pw2 = st.text_input("Confirm password", type="password", key="reg_pw2")
        if st.button("Register"):
            if user_exists(reg_username):
                st.error("Username already exists.")
            elif reg_pw1 != reg_pw2:
                st.error("Passwords do not match.")
            elif not reg_username or not reg_pw1:
                st.error("Username and password cannot be empty.")
            else:
                if register_user(reg_username, reg_pw1):
                    st.session_state.logged_in = True
                    st.session_state.username = reg_username
                    st.success(f"Welcome, {reg_username}!")
                    st.rerun()

    st.stop()  # prevent the rest of the app from running
else:
    st.sidebar.success(f"Logged in as {st.session_state.username}")
    if st.sidebar.button("🚪 Logout"):
        for key in ["logged_in", "username", "userid", "ratings", "movie_choices"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.title("🍿 Rate Some Movies")

    search_query = st.text_input("🔍 Search for a movie:", key="search_query")
    
    if st.button("🔁 Suggest Movies For Rating", on_click=reset_search):
        rated_ids = set(st.session_state.ratings.keys())
        fresh_candidates = [
            m for m in st.session_state.movie_pool if m["movieid"] not in rated_ids
        ]
        st.session_state.movie_choices = random.sample(fresh_candidates, k=N_MOVIES_VOTE)
        st.rerun()

    if search_query:
        with connect_db() as conn:
            query = """
                SELECT m.movieid, m.title, m.year, l.tmdbid
                FROM movies m
                JOIN links l ON m.movieid = l.movieid
                WHERE LOWER(m.title) LIKE %s AND l.tmdbid IS NOT NULL
                LIMIT 5;
            """
            df_search_results = pd.read_sql(query, conn, params=(f"%{search_query.lower()}%",))
            search_results = df_search_results.to_dict("records")

        if search_results:
            st.session_state.movie_choices = search_results
        else:
            st.warning("No movies found with that title.")
            st.stop()  # prevent error when trying to display movie cards


    
    cols = st.columns(N_MOVIES_VOTE)

    for idx, movie in enumerate(st.session_state.movie_choices):
        with cols[idx]:
            with st.container():
                # Top part: title and poster
                # Fixed-height title box (e.g. 3 lines max)
                st.markdown(
                    f"<div style='height: 80px; overflow: hidden; font-weight: bold'>{movie['title']} ({movie['year']})</div>",
                    unsafe_allow_html=True
                )
                tmdb_movie_info = get_tmdb_movie_info(movie["tmdbid"])
                poster_url = tmdb_movie_info["poster_url"]
                if poster_url:
                    st.image(poster_url, use_container_width=True)
                else:
                    st.text("(No poster found)")

                # TMDb rating
                rating_val = tmdb_movie_info.get("vote_average")
                if rating_val is not None:
                    st.markdown(f"TMDb Rating: ⭐ {rating_val:.1f}/10")

                # Spacer to push rating UI to bottom
                st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
                st.markdown("<div style='flex-grow:1'></div>", unsafe_allow_html=True)

                # Rating slider
                rating_key = f"rating_{movie['movieid']}"
                feedback = st.feedback("stars", key=f"fb_{movie['movieid']}")
                rating = feedback + 1 if feedback else None
                
                # Your rating (if any)
                current_rating = get_user_rating(st.session_state.userid, movie["movieid"])
                if current_rating:
                    st.markdown(f"Your Rating: 🌟 {current_rating}/5")
                    
                if (rating is not None) and (rating != current_rating):
                    st.session_state.ratings[movie["movieid"]] = rating

                    if "userid" in st.session_state:
                        insert_rating(
                            user_id=st.session_state.userid,
                            movie_id=movie["movieid"],
                            rating=rating
                        )

                    rated_ids = set(st.session_state.ratings.keys())
                    already_shown_ids = {m["movieid"] for m in st.session_state.movie_choices}
                    excluded_ids = rated_ids.union(already_shown_ids)
                    fresh_pool = [m for m in st.session_state.movie_pool if m["movieid"] not in excluded_ids]

                    if fresh_pool:
                        new_movie = random.choice(fresh_pool)
                        st.session_state.movie_choices[idx] = new_movie
                        st.rerun()

    # Automatically display current ratings table below the movie selection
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
        df_all_ratings = pd.read_sql(query, conn)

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


    # THIS IS SOME TESTING WITH BUTTONS FOR DELETION AND REDOING RATING INSTEAD OF THE DF TABLE DISPLAY ABOVE
    # if not df_all_ratings.empty:
    #     df_all_ratings.columns = [col.lower() for col in df_all_ratings.columns]
    #     df_all_ratings["timestamp"] = pd.to_datetime(df_all_ratings["timestamp"], unit="s")

    #     with st.container():
    #         for idx, row in df_all_ratings.iterrows():
    #             col1, col2, col3, col4, col5 = st.columns([3, 1, 2, 2, 1])
    #             col1.write(row["title"])
    #             col2.write(str(row["year"]))

    #             # Set default selection to current rating - 1 (feedback is 0-indexed)
    #             col3.feedback(
    #                 "stars",
    #                 key=f"rate_table_{row['movieid']}",
    #                 on_change=lambda r=row["rating"], m=row["movieid"]: handle_rating_change(m, r, -1)
    #             )

    #             col4.write(row["timestamp"].strftime("%Y-%m-%d"))
    #             if col5.button("🗑️", key=f"delete_{idx}"):
    #                 delete_rating(st.session_state.userid, int(row["movieid"]))
    # else:
    #     st.info("You haven't rated any movies yet.")