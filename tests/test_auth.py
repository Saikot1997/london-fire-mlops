import pytest
import uuid
from fastapi.testclient import TestClient
from src.api.backend_api import app, create_jwt_token, get_user_from_token, hash_password, check_password, JWT_SECRET_KEY, JWT_ALGORITHM
from fastapi import Request, HTTPException, status
from datetime import timedelta
from unittest.mock import MagicMock, patch
import jwt

client = TestClient(app)

def create_unique_user():
    return f"testuser_{uuid.uuid4().hex[:8]}", "securepassword123"

# --- Fixtures for DB mocking ---

class DummyResult:
    def __init__(self, fetchone=None, scalar=None):
        self._fetchone = fetchone
        self._scalar = scalar
    def fetchone(self):
        return self._fetchone
    def scalar(self):
        return self._scalar

class DummyConn:
    def __init__(self):
        self.users = {}
        self.next_id = 1
    async def execute(self, query, params):
        query_str = str(query)
        # Register: check if user exists
        if "SELECT 1 FROM users WHERE username" in query_str:
            if params["username"] in self.users:
                return DummyResult(fetchone=(1,))
            else:
                return DummyResult(fetchone=None)
        # Register: insert user
        if "INSERT INTO users" in query_str:
            user_id = self.next_id
            self.users[params["username"]] = {
                "userid": user_id,
                "password": params["password"]
            }
            self.next_id += 1
            return DummyResult(scalar=user_id)
        # Login: get user
        if "SELECT userid, password FROM users WHERE username" in query_str:
            user = self.users.get(params["username"])
            if user:
                return DummyResult(fetchone=(user["userid"], user["password"]))
            else:
                return DummyResult(fetchone=None)
        return DummyResult()

@pytest.fixture(autouse=True)
def patch_db(monkeypatch):
    conn = DummyConn()
    async def get_db_conn_override():
        yield conn
    monkeypatch.setattr("src.api.backend_api.get_db_conn", get_db_conn_override)
    yield

# --- Tests ---

def test_register_success():
    username, password = create_unique_user()
    response = client.post("/auth/register", json={"username": username, "password": password})
    assert response.status_code == 200
    data = response.json()
    assert "token" in data
    assert isinstance(data["user_id"], int)

def test_register_duplicate_user():
    username, password = create_unique_user()
    client.post("/auth/register", json={"username": username, "password": password})
    response = client.post("/auth/register", json={"username": username, "password": password})
    assert response.status_code == 409
    assert response.json()["detail"] == "Username already exists"

def test_register_empty_username():
    response = client.post("/auth/register", json={"username": "", "password": "somepassword"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Username cannot be empty"

def test_register_empty_password():
    response = client.post("/auth/register", json={"username": "testuser", "password": ""})
    assert response.status_code == 400
    assert response.json()["detail"] == "Password cannot be empty"

def test_login_success():
    username, password = create_unique_user()
    client.post("/auth/register", json={"username": username, "password": password})
    response = client.post("/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200
    data = response.json()
    assert "token" in data
    assert isinstance(data["user_id"], int)

def test_login_wrong_password():
    username, password = create_unique_user()
    client.post("/auth/register", json={"username": username, "password": password})
    response = client.post("/auth/login", json={"username": username, "password": "wrongpassword"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid credentials"

def test_login_nonexistent_user():
    response = client.post("/auth/login", json={"username": "ghost_user_xyz", "password": "doesntmatter"})
    assert response.status_code == 401
    assert response.json()["detail"] == "User not found"

def test_create_jwt_token_structure():
    token = create_jwt_token(123)
    decoded = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    assert decoded["sub"] == "123"
    assert "exp" in decoded
    assert isinstance(decoded["exp"], int)

def test_get_user_from_token_valid():
    token = create_jwt_token(456)
    request = MagicMock()
    request.headers = {"Authorization": f"Bearer {token}"}
    user_id = get_user_from_token(request)
    assert user_id == 456

def test_get_user_from_token_missing_header():
    request = MagicMock()
    request.headers = {}
    with pytest.raises(HTTPException) as exc:
        get_user_from_token(request)
    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Missing or invalid token" in str(exc.value.detail)

def test_get_user_from_token_invalid_token():
    request = MagicMock()
    request.headers = {"Authorization": "Bearer invalid.token.value"}
    with pytest.raises(HTTPException) as exc:
        get_user_from_token(request)
    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Invalid token" in str(exc.value.detail)

def test_get_user_from_token_expired():
    token = create_jwt_token(999, expiration_time=timedelta(seconds=-1))
    request = MagicMock()
    request.headers = {"Authorization": f"Bearer {token}"}
    with pytest.raises(HTTPException) as exc:
        get_user_from_token(request)
    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert "expired" in str(exc.value.detail).lower()

def test_hash_and_check_password_success():
    password = "secure_pass"
    hashed = hash_password(password)
    assert hashed != password
    assert check_password(password, hashed) is True

def test_check_password_failure():
    password = "password123"
    wrong_password = "wrongpass"
    hashed = hash_password(password)
    assert check_password(wrong_password, hashed) is False