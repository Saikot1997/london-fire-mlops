import pytest
from unittest.mock import patch, MagicMock
import src.app.app as app_module

@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    app_module.get_movies_pool.clear()
    app_module.get_tmdb_movie_info.clear()

def test_get_movies_pool_success():
    with patch("src.app.app.requests.get") as mock_get:
        mock_get.return_value.ok = True
        mock_get.return_value.json.return_value = [{"movieid": 1, "title": "Test"}]
        result = app_module.get_movies_pool(n=1)
        assert isinstance(result, list)
        assert result[0]["movieid"] == 1

def test_get_movies_pool_failure():
    with patch("src.app.app.requests.get") as mock_get:
        mock_get.return_value.ok = False
        result = app_module.get_movies_pool(n=1)
        assert result == []

def test_get_tmdb_movie_info_success():
    with patch("src.app.app.requests.get") as mock_get:
        mock_get.return_value.ok = True
        mock_get.return_value.json.return_value = {
            "poster_path": "/poster.jpg",
            "vote_average": 8.5,
            "vote_count": 100
        }
        info = app_module.get_tmdb_movie_info(123)
        assert info["poster_url"] is not None
        assert info["poster_url"].endswith("/poster.jpg")
        assert info["vote_average"] == 8.5
        assert info["vote_count"] == 100

def test_get_tmdb_movie_info_failure():
    with patch("src.app.app.requests.get", side_effect=Exception("fail")):
        info = app_module.get_tmdb_movie_info(123)
        assert info["poster_url"] is None
        assert info["vote_average"] is None

def test_insert_rating_success():
    with patch("src.app.app.requests.post") as mock_post, patch("src.app.app.st") as mock_st:
        mock_post.return_value.ok = True
        app_module.insert_rating(1, 2, 5)
        mock_post.assert_called_once()

def test_insert_rating_failure():
    with patch("src.app.app.requests.post") as mock_post, patch("src.app.app.st") as mock_st:
        mock_post.return_value.ok = False
        mock_post.return_value.json.return_value = {"detail": "fail"}
        app_module.insert_rating(1, 2, 5)
        mock_st.error.assert_called_once()

def test_fetch_recommendations_success():
    with patch("src.app.app.requests.get") as mock_get:
        mock_get.return_value.ok = True
        mock_get.return_value.json.return_value = [1, 2, 3]
        app_module.st.session_state.model = "svd"  # or "hybrid" or "tfidf"
        result = app_module.fetch_recommendations(1, 3)
        assert result == [1, 2, 3]

def test_fetch_recommendations_failure():
    with patch("src.app.app.requests.get") as mock_get:
        mock_get.return_value.ok = False
        app_module.st.session_state.model = "svd"
        result = app_module.fetch_recommendations(1, 3)
        assert result == []

def test_get_user_rating_success():
    with patch("src.app.app.requests.get") as mock_get, patch("src.app.app.st") as mock_st:
        mock_get.return_value.ok = True
        mock_get.return_value.json.return_value = {"rating": 4}
        mock_st.session_state.request_headers = {}
        result = app_module.get_user_rating(1, 2)
        assert result == 4

def test_get_user_rating_failure():
    with patch("src.app.app.requests.get") as mock_get, patch("src.app.app.st") as mock_st:
        mock_get.return_value.ok = False
        mock_get.return_value.json.return_value = {"detail": "fail"}
        mock_st.session_state.request_headers = {}
        app_module.get_user_rating(1, 2)
        mock_st.error.assert_called_once()