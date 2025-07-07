import types
from fastapi.testclient import TestClient
from unittest.mock import patch
from src.api.backend_api import app, get_db_conn, get_user_from_token
import pytest

@pytest.fixture(autouse=True)
def override_dependencies():
    app.dependency_overrides[get_db_conn] = override_get_db_conn
    app.dependency_overrides[get_user_from_token] = override_get_user_from_token
    yield
    app.dependency_overrides = {}

class DummyAsyncResult:
    def fetchall(self):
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

def test_svd_user_recommendations():
    """Test the /svd/recommend endpoint with a mocked recommend_svd function."""
    with patch("src.api.backend_api.recommend_svd.recommend_svd", return_value=[101, 102, 103]):
        response = client.get("/svd/recommend/1?n=3")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert data == [101, 102, 103]

def test_svd_trigger_training():
    """Test the /svd/train endpoint with a mocked train_svd function."""
    with patch("src.api.backend_api.train_svd.train_svd") as mock_train:
        response = client.post("/svd/train")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "retrained"
    mock_train.assert_called_once()

def test_tfidf_user_recommendations():
    """Test the /tfidf/recommend endpoint with a mocked recommend_tfidf function."""
    with patch("src.api.backend_api.recommend_tfidf.recommend_tfidf", return_value=[201, 202, 203]):
        response = client.get("/tfidf/recommend/1?n=3")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert data == [201, 202, 203]

def test_tfidf_trigger_training():
    """Test the /tfidf/train endpoint with a mocked train_tfidf function."""
    with patch("src.api.backend_api.train_tfidf.train_tfidf") as mock_train:
        response = client.post("/tfidf/train")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "retrained"
    mock_train.assert_called_once()

def test_hybrid_user_recommendations():
    """Test the /hybrid/recommend endpoint with a mocked hybrid_recommend function."""
    with patch("src.api.backend_api.recommend_hybrid.hybrid_recommend", return_value=[301, 302, 303]):
        response = client.get("/hybrid/recommend/1?n=3")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert data == [301, 302, 303]

def test_hybrid_trigger_training():
    """Test the /hybrid/train endpoint with a mocked train_hybrid function."""
    with patch("src.api.backend_api.train_hybrid.train_hybrid") as mock_train:
        response = client.post("/hybrid/train")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "retrained"
    mock_train.assert_called_once()