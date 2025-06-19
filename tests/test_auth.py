import pytest
import uuid
from fastapi.testclient import TestClient
from src.api.backend_api import app, create_jwt_token, get_user_from_token, hash_password, check_password, JWT_SECRET_KEY, JWT_ALGORITHM
from fastapi import HTTPException, status
from datetime import timedelta
import jwt
import pytest
from src.api.backend_api import app, get_db_conn
from fastapi import Request, HTTPException, status

# Persistent dummy DB for all tests in this session
users_db = {}
next_id = [1]

class DummyResult:
    def __init__(self, fetchone=None, scalar=None):
        self._fetchone = fetchone
        self._scalar = scalar
    def fetchone(self):
        return self._fetchone
    def scalar(self):
        return self._scalar

class DummyConn:
    async def execute(self, query, params):
        query_str = str(query)
        if "SELECT 1 FROM users WHERE username" in query_str:
            if params["username"] in users_db:
                return DummyResult(fetchone=(1,))
            else:
                return DummyResult(fetchone=None)
        if "INSERT INTO users" in query_str:
            user_id = next_id[0]
            # Hash the password before storing
            hashed_pw = params["password"]
            # Only hash if not already hashed (avoid double hashing in some test cases)
            if not hashed_pw.startswith("$2b$"):
                hashed_pw = hash_password(hashed_pw)
            users_db[params["username"]] = {
                "userid": user_id,
                "password": hashed_pw
            }
            next_id[0] += 1
            return DummyResult(scalar=user_id)
        if "SELECT userid, password FROM users WHERE username" in query_str:
            user = users_db.get(params["username"])
            if user:
                return DummyResult(fetchone=(user["userid"], user["password"]))
            else:
                return DummyResult(fetchone=None)
        return DummyResult()

async def get_db_conn_override():
    yield DummyConn()

@pytest.fixture(autouse=True)
def patch_db():
    app.dependency_overrides[get_db_conn] = get_db_conn_override
    yield
    app.dependency_overrides = {}

client = TestClient(app)

def create_unique_user():
    return f"testuser_{uuid.uuid4().hex[:8]}", "securepassword123"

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
    
def test_create_jwt_token_structure():
    token = create_jwt_token(123)
    decoded = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    assert decoded["sub"] == "123"
    assert "exp" in decoded
    assert isinstance(decoded["exp"], int)

def test_get_user_from_token_valid():
    token = create_jwt_token(456)
    request = type("Request", (), {"headers": {"Authorization": f"Bearer {token}"}})
    user_id = get_user_from_token(request)
    assert user_id == 456

def test_get_user_from_token_missing_header():
    request = type("Request", (), {"headers": {}})
    try:
        get_user_from_token(request)
    except HTTPException as exc:
        assert exc.status_code == status.HTTP_401_UNAUTHORIZED
        assert "Missing or invalid token" in str(exc.detail)
    else:
        assert False, "Expected HTTPException"

def test_get_user_from_token_invalid_token():
    request = type("Request", (), {"headers": {"Authorization": "Bearer invalid.token.value"}})
    try:
        get_user_from_token(request)
    except HTTPException as exc:
        assert exc.status_code == status.HTTP_401_UNAUTHORIZED
        assert "Invalid token" in str(exc.detail)
    else:
        assert False, "Expected HTTPException"

def test_get_user_from_token_expired():
    import datetime
    expired_token = jwt.encode(
        {"sub": "999", "exp": datetime.datetime.utcnow() - datetime.timedelta(seconds=1)},
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    request = type("Request", (), {"headers": {"Authorization": f"Bearer {expired_token}"}})
    try:
        get_user_from_token(request)
    except HTTPException as exc:
        assert exc.status_code == status.HTTP_401_UNAUTHORIZED
        assert "expired" in str(exc.detail).lower()
    else:
        assert False, "Expected HTTPException"