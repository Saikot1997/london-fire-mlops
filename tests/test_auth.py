import pytest
import uuid
from fastapi.testclient import TestClient
from src.api.backend_api import app
from src.api.backend_api import (
    create_jwt_token,
    get_user_from_token,
    hash_password,
    check_password,
    JWT_SECRET_KEY,
    JWT_ALGORITHM,
)
from fastapi import Request, HTTPException, status
from datetime import timedelta, datetime
from unittest.mock import MagicMock
import jwt


client = TestClient(app)

# Fixtures
def create_unique_user():
    return f"testuser_{uuid.uuid4().hex[:8]}", "securepassword123"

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
    # Register first time
    client.post("/auth/register", json={"username": username, "password": password})
    # Try to register again with the same username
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
    # Register first
    client.post("/auth/register", json={"username": username, "password": password})
    # Now login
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


# --- create_jwt_token ---
def test_create_jwt_token_structure():
    token = create_jwt_token(123)
    decoded = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    assert decoded["sub"] == "123"
    assert "exp" in decoded
    assert isinstance(decoded["exp"], int)


# --- get_user_from_token ---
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
    token = create_jwt_token(999, expiration_time=timedelta(seconds=-1))  # Already expired
    request = MagicMock()
    request.headers = {"Authorization": f"Bearer {token}"}
    with pytest.raises(HTTPException) as exc:
        get_user_from_token(request)
    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert "expired" in str(exc.value.detail).lower()


# --- hash_password / check_password ---
def test_hash_and_check_password_success():
    password = "secure_pass"
    hashed = hash_password(password)
    assert hashed != password  # Must be different
    assert check_password(password, hashed) is True

def test_check_password_failure():
    password = "password123"
    wrong_password = "wrongpass"
    hashed = hash_password(password)
    assert check_password(wrong_password, hashed) is False