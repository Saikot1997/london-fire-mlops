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
    def fetchall(self):
        # Add 'rating' and 'timestamp' fields to match the endpoint's expected output
        return [
            types.SimpleNamespace(_mapping={
                "movieid": 1,
                "title": "Test Movie",
                "year": 2020,
                "tmdbid": 123,
                "rating": 5,
                "timestamp": 1718800000
            })
        ]
    def fetchone(self):
        return (5,)
    def scalar(self):
        return 1

class DummyAsyncConn:
    async def execute(self, *args, **kwargs):
        return DummyAsyncResult()

async def override_get_db_conn():
    yield DummyAsyncConn()

def override_get_user_from_token(request=None):
    return 1


client = TestClient(app)

def test_update_rating():
    response = client.post(
        "/update_rating",
        json={"movie_id": 1, "rating": 5},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["message"] == "Rating stored successfully"

def test_all_user_ratings():
    response = client.get(
        "/all_user_ratings",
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

def test_get_user_rating():
    response = client.get(
        "/get_user_rating",
        params={"movie_id": 1},
        headers={"Authorization": "Bearer faketoken"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "rating" in data
    assert data["rating"] == 5

def test_search_movies():
    response = client.get(
        "/search_movies",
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