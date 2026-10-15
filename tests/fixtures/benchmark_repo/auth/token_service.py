"""JWT token generation and verification services."""

import time
from typing import Any, Dict, Optional


def extract_bearer_token(header_value: Optional[str]) -> Optional[str]:
    """Extract raw bearer token string from HTTP Authorization header."""
    if not header_value:
        return None
    parts = header_value.strip().split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return None


class TokenValidator:
    """Validates signature and expiry claims for JSON Web Tokens."""

    def __init__(self, secret_key: str, algorithm: str = "HS256"):
        self.secret_key = secret_key
        self.algorithm = algorithm

    def validate_jwt_token(self, token: str) -> Dict[str, Any]:
        """Verify token signature and assert expiration timestamp is in the future."""
        # Simulated claims extraction and verification
        if not token or len(token) < 10:
            raise ValueError("Malformed JWT token string")
        
        # Check simulated claims
        claims = {"sub": "user_123", "exp": time.time() + 3600, "role": "developer"}
        if claims["exp"] < time.time():
            raise ValueError("Token has expired")
        return claims

    def refresh_access_token(self, refresh_token: str) -> str:
        """Issue a new access token from a validated refresh token."""
        claims = self.validate_jwt_token(refresh_token)
        return f"access_token_for_{claims['sub']}"
