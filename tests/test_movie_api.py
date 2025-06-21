import types
from fastapi.testclient import TestClient
from src.api.backend_api import app, get_db_conn, get_user_from_token
import pytest

@pytest.fixture(autouse=True)
def override_dependencies():
    from src.api.backend_api import app, get_db_conn, get_user_from_token
    app.dependency_overrides[get_db_conn] = override_get_db_conn
    app.dependency_overrides[get_user_from_token] = override_get_user_from_token
    yield
    app.dependency_overrides = {}
    
class DummyAsyncResult:
    def __init__(self, n=1, movie_id=None, search_query=None):
        self.n = n
        self.movie_id = movie_id
        self.search_query = search_query
    def fetchall(self):
        # For search, return empty list if query is "nonexistentmovie"
        if self.search_query == "nonexistentmovie":
            return []
        if self.n == 0:
            return []
        return [
            types.SimpleNamespace(_mapping={
                "movieid": 1,
                "title": "Test Movie",
                "year": 2020,
                "tmdbid": 123,
                "rating": 5,
                "timestamp": 1718800000
            })
        ][:self.n]
    def fetchone(self):
        if self.movie_id == 1:
            return (5,)
        return None
    def scalar(self):
        return 1

class DummyAsyncConn:
    async def execute(self, query, params=None):
        n = 1
        movie_id = None
        search_query = None
        if params:
            n = params.get("n", n)
            movie_id = params.get("movie_id", None)
            # For search, extract the query string (strip % wildcards)
            if "query" in params:
                # Remove % wildcards for matching
                search_query = params["query"].replace("%", "")
        return DummyAsyncResult(n=n, movie_id=movie_id, search_query=search_query)

async def override_get_db_conn():
    yield DummyAsyncConn()

def override_get_user_from_token(request=None):
    return 1


client = TestClient(app)

def test_update_user_rating():
    response = client.post(
        "/ratings/update",
        json={"movie_id": 1, "rating": 5},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["message"] == "Rating stored successfully"
    
def test_update_user_rating_invalid_data():
    response = client.post(
        "/ratings/update",
        json={"movie_id": "invalid", "rating": "five"},  # Invalid types
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 422  # Unprocessable Entity for invalid data types
    
def test_update_user_rating_missing_fields():
    response = client.post(
        "/ratings/update",
        json={"movie_id": 1},  # Missing 'rating'
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 422  # Unprocessable Entity for missing fields
    
def test_get_all_user_ratings():
    response = client.get(
        "/ratings/user_all",
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0
    rating = data[0]
    assert rating["movieid"] == 1
    assert rating["title"] == "Test Movie"
    assert rating["year"] == 2020
    assert "rating" in rating
    assert "timestamp" in rating

def test_user_rating_by_movie_id():
    response = client.get(
        "/ratings/user",
        params={"movie_id": 1},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "rating" in data
    assert data["rating"] == 5

def test_search_movies_by_title():
    response = client.get(
        "/movies/search",
        params={"query": "test"},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0
    movie = data[0]
    assert movie["movieid"] == 1
    assert movie["title"] == "Test Movie"
    assert movie["year"] == 2020
    assert movie["tmdbid"] == 123
    
def test_get_list_of_movies():
    response = client.get(
        "/movies/list",
        params={"n": 1},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 1
    movie = data[0]
    assert movie["movieid"] == 1
    assert movie["title"] == "Test Movie"
    assert movie["year"] == 2020
    assert movie["tmdbid"] == 123
    
def test_get_list_of_movies_empty():
    response = client.get(
        "/movies/list",
        params={"n": 0},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    print(data)
    assert len(data) == 0
    
def test_get_list_of_movies_invalid_n():
    response = client.get(
        "/movies/list",
        params={"n": -1},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 422  # Unprocessable Entity for invalid query parameters

def test_get_user_rating_by_movie_id_not_found():
    response = client.get(
        "/ratings/user",
        params={"movie_id": 999999999999},  # Assuming this movieId does not exist
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "rating" in data
    assert data["rating"] is None  # Should return None if no rating exists for this movieId
    
def test_get_user_rating_by_movie_id_no_rating():
    # Assuming the user has not rated this movie
    response = client.get(
        "/ratings/user",
        params={"movie_id": 9999},  # Assuming this movieId does not exist
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "rating" in data
    assert data["rating"] is None  # Should return None if no rating exists for this movieId
    
def test_search_movies_by_title_no_results():
    response = client.get(
        "/movies/search",
        params={"query": "nonexistentmovie"},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 0  # Should return an empty list if no movies match
    
