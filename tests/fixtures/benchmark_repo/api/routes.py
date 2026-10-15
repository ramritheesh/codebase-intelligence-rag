"""HTTP API routing endpoints for authentication and user management."""

from typing import Any, Dict
from auth.token_service import TokenValidator, extract_bearer_token
from models.user import UserRepository
from utils.crypto import hash_password, verify_password


def register_user_endpoint(payload: Dict[str, str], user_repo: UserRepository) -> Dict[str, Any]:
    """Handle new user registration, hash incoming password, and store in database."""
    email = payload.get("email")
    raw_password = payload.get("password")
    if not email or not raw_password:
        return {"error": "Missing email or password", "status_code": 400}

    existing = user_repo.find_by_email(email)
    if existing:
        return {"error": "Email already registered", "status_code": 409}

    pwd_hash = hash_password(raw_password)
    new_user = user_repo.create_user(email=email, password_hash=pwd_hash)
    return {"user_id": new_user.user_id, "email": new_user.email, "status_code": 201}


def login_endpoint(payload: Dict[str, str], user_repo: UserRepository, validator: TokenValidator) -> Dict[str, Any]:
    """Verify credentials and issue access token upon successful authentication."""
    email = payload.get("email")
    password = payload.get("password")
    user = user_repo.find_by_email(email)
    if not user or not verify_password(password, user.password_hash):
        return {"error": "Invalid email or password", "status_code": 401}

    token = f"jwt_access_token_for_{user.user_id}"
    return {"access_token": token, "token_type": "bearer", "status_code": 200}
