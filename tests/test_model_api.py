import types
from fastapi.testclient import TestClient
from unittest.mock import patch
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

def test_als_user_recommendations():
    """Test the /als/recommend endpoint with a mocked recommend_als function."""
    with patch("src.api.backend_api.predict_cf.recommend_als", return_value=[42, 43, 44]):
        response = client.get("/als/recommend/1?n=3")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert data == [42, 43, 44]

def test_als_trigger_training():
    """Test the /als/train endpoint with a mocked train_cf function."""
    with patch("src.api.backend_api.train_cf.train_cf") as mock_train:
        response = client.post("/als/train")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "retrained"
    mock_train.assert_called_once()