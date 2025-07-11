# streamlit_app.py

import streamlit as st
import pandas as pd
import random
import requests
import os
from dotenv import load_dotenv
from typing import Optional

# ========== Load Environment Variables ==========
load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# ========== Streamlit Config ==========
st.set_page_config(page_title="Movie Recommender", page_icon="static/favicon.ico", layout="wide")
N_MOVIES_VOTE = 5
N_ROWS_RECOMMEND = 2
N_COLS_RECOMMEND = 5  # Total recommendations = N_ROWS_RECOMMEND * N_COLS_RECOMMEND
N_MOVIES_POOL = 9000  # Total movies to load into the pool


def login_user(username, password):
    try:
        response = requests.post(
            f"{API_BASE_URL}/auth/login",
            json={"username": username, "password": password},
            timeout=5
        )
        if response.status_code == 200:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.session_state.userid = response.json()["user_id"]
            st.session_state.jwt_token = response.json()["token"]
            st.session_state.request_headers = {"Content-Type": "application/json",
                                                "Authorization": f"Bearer {st.session_state.jwt_token}"}
            st.success(f"Welcome back, {password}!")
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
                st.session_state.jwt_token = response.json()["token"]
                st.session_state.request_headers = {"Content-Type": "application/json",
                                                "Authorization": f"Bearer {st.session_state.jwt_token}"}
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
    res = requests.get(f"{API_BASE_URL}/movies/list?n={n}")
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

@st.cache_data
def get_tmdb_info_batch(movies):
    return {m["tmdbid"]: get_tmdb_movie_info(m["tmdbid"]) for m in movies}

def insert_rating(user_id: int, movie_id: int, rating: float):
    payload = {
        "movie_id": movie_id,
        "rating": rating
    }
    res = requests.post(f"{API_BASE_URL}/ratings/update", json=payload, headers=st.session_state.request_headers)
    if not res.ok:
        st.error(f"Failed to store rating: {res.json().get('detail', 'Unknown error')}")

def fetch_recommendations(user_id, n):
    # res = requests.get(f"{API_BASE_URL}/als/recommend/{user_id}?n={n}")
    res = requests.get(f"{API_BASE_URL}/{st.session_state.model}/recommend/{user_id}?n={n}")
    return res.json() if res.ok else []

def refresh_recommendations():
    if "userid" in st.session_state:
        st.session_state.recommendations = fetch_recommendations(st.session_state.userid, N_ROWS_RECOMMEND*N_COLS_RECOMMEND)
        # svd_recommendations = recommend_svd(st.session_state.userid, N_ROWS_RECOMMEND*N_COLS_RECOMMEND)
        # st.session_state.recommendations = [mid for mid,_ in svd_recommendations]
            
def reset_search():
    st.session_state["search_query"] = ""
    
def get_user_rating(user_id, movie_id):
    res = requests.get(
        f"{API_BASE_URL}/ratings/user",
        params={"movie_id": movie_id},
        headers=st.session_state.request_headers
    )

    if not res.ok:
        st.error(f"Failed to get rating: {res.json().get('detail', 'Unknown error')}")
        return None
    
    return res.json()["rating"]

def display_user_ratings():
    st.subheader("📊 All Your Ratings")

    res = requests.get(f"{API_BASE_URL}/ratings/user_all", headers=st.session_state.request_headers)
    df_all_ratings = pd.DataFrame(res.json()) if res.ok else pd.DataFrame()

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
    
def run_search(query):
    headers = st.session_state.request_headers
    res = requests.get(f"{API_BASE_URL}/movies/search", params={"query": query}, headers=headers)

    if res.ok:
        search_results = res.json()
        if search_results:
            st.session_state.movie_choices = search_results
        else:
            st.warning("No movies found with that title.")
            st.stop()
    else:
        st.error(res.json().get("detail", "Failed to fetch search results"))

def display_movie_card(movie: dict, idx: Optional[int] = None, allow_rating: bool = True, is_recommendation: bool = False, tmdb_info=None):
    """
    Display a single movie card with poster, title, TMDb rating, and user rating feedback.
    Optionally allows user feedback.
    """
    if tmdb_info is None:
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
        st.image(os.path.join(os.path.dirname(__file__), "assets", "no_poster.jpg"), use_container_width=True)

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

def main():
    """
    Main function to run the Streamlit app.
    Handles user login, movie rating, and recommendations.
    """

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
        # Safety check: ensure we don't sample more movies than available
        available_movies = len(st.session_state.movie_pool)
        sample_size = min(N_MOVIES_VOTE, available_movies) if available_movies > 0 else 0
        st.session_state.movie_choices = random.sample(st.session_state.movie_pool, k=sample_size) if sample_size > 0 else []
    if "recommendations" not in st.session_state:
        st.session_state.recommendations = []
    if "jwt_token" not in st.session_state:
        st.session_state.jwt_token = ""
    if "request_headers" not in st.session_state:
        st.session_state.request_headers = {}
    if "model" not in st.session_state:
        st.session_state.model = "hybrid"
        
    # ========== Global Layout Style ==========
    st.markdown(
        """
        <style>
            [data-testid="stAppViewContainer"] {
                max-width: 1440px;
                margin: auto;
                padding-left: 0rem;
                padding-right: 0rem;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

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

        st.stop()  # prevent the rest of the app from running
    else:
        st.sidebar.success(f"Logged in as {st.session_state.username}")
        if st.sidebar.button("🚪 Logout"):
            for key in ["logged_in", "username", "userid", "ratings", "movie_choices"]:
                st.session_state.pop(key, None)
            st.rerun()


        ### Rating Section
        st.title("🍿 Rate Some Movies")

        # Search bar
        search_query = st.text_input("🔍 Search for a movie:", key="search_query")
        if search_query:
            run_search(search_query)
        
        # Suggest movies button
        if st.button("🔁 Suggest Movies For Rating", on_click=reset_search):
            rated_ids = set(st.session_state.ratings.keys())
            fresh_candidates = [
                m for m in st.session_state.movie_pool if m["movieid"] not in rated_ids
            ]
            # Safety check: ensure we don't sample more movies than available
            available_candidates = len(fresh_candidates)
            sample_size = min(N_MOVIES_VOTE, available_candidates) if available_candidates > 0 else 0
            st.session_state.movie_choices = random.sample(fresh_candidates, k=sample_size) if sample_size > 0 else []
            st.rerun()

        # Display movie cards for rating
        cols = st.columns(N_MOVIES_VOTE)
        tmdb_info_dict = get_tmdb_info_batch([m for _,m in enumerate(st.session_state.movie_choices)])
        for idx, movie in enumerate(st.session_state.movie_choices):
            with cols[idx]:
                tmdb_info = tmdb_info_dict.get(movie["tmdbid"], {})
                display_movie_card(movie, idx=idx, allow_rating=True, is_recommendation=False, tmdb_info=tmdb_info)

        st.markdown("---")
        
        
        ### Display all user ratings
        display_user_ratings()

        st.markdown("---")
        
        
        ### Recommendations Section
        st.subheader("🎯 Recommended for you")
        st.subheader("Model Selection")
        # Show the radio and bind it to the session state
        st.radio(
            "Choose recommendation model:",
            options=["hybrid", "svd", "tfidf"],
            index=["hybrid", "svd", "tfidf"].index(st.session_state.model),
            key="model",
            horizontal=True,
            on_change=refresh_recommendations()
        )
        if st.button("🔄 Update Recommendations"):
            with st.spinner("Retraining model..."):
                # requests.post(f"{API_BASE_URL}/als/train")
                requests.post(f"{API_BASE_URL}/{st.session_state.model}/train")
                st.success("Model retrained successfully!")
            refresh_recommendations()
        
        # --- Collaborative Filtering Recommendations ---
        if st.session_state.recommendations:
            rec_ids = [int(mid) for mid in st.session_state.recommendations]
            # rated_ids = set(st.session_state.ratings.keys())
            # rec_ids = [mid for mid in rec_ids if mid not in rated_ids]

            res = requests.get(f"{API_BASE_URL}/movies/details", params={"movie_ids": rec_ids})
            if res.ok:
                df_rec = pd.DataFrame(res.json())
            else:
                st.error("Failed to fetch movie details.")
                df_rec = pd.DataFrame()

            for row_start in range(0, len(df_rec), N_COLS_RECOMMEND):
                cols = st.columns(N_COLS_RECOMMEND)
                tmdb_info_dict = get_tmdb_info_batch([m for _, (_,m) in enumerate(df_rec.iloc[row_start:row_start + N_COLS_RECOMMEND].iterrows())])
                for idx, (_, movie) in enumerate(df_rec.iloc[row_start:row_start + N_COLS_RECOMMEND].iterrows()):
                    with cols[idx]:
                        tmdb_info = tmdb_info_dict.get(movie.to_dict()["tmdbid"], {})
                        display_movie_card(movie.to_dict(), idx=idx, allow_rating=True, is_recommendation=True, tmdb_info=tmdb_info)
                        

if __name__ == "__main__":
    main()