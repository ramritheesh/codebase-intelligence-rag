"""Cryptographic and password security utilities."""

import hashlib
import hmac
import os


def hash_password(raw_password: str) -> str:
    """Hash password using PBKDF2 with SHA-256 and a random salt."""
    salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", raw_password.encode("utf-8"), salt, 100000)
    return f"{salt.hex()}${key.hex()}"


def verify_password(raw_password: str, stored_hash: str) -> bool:
    """Verify raw password against salt$hash representation."""
    salt_hex, key_hex = stored_hash.split("$")
    salt = bytes.fromhex(salt_hex)
    expected_key = bytes.fromhex(key_hex)
    candidate_key = hashlib.pbkdf2_hmac("sha256", raw_password.encode("utf-8"), salt, 100000)
    return constant_time_compare(candidate_key.hex(), expected_key.hex())


def constant_time_compare(val_a: str, val_b: str) -> bool:
    """Compare two strings in constant time to prevent timing attacks."""
    return hmac.compare_digest(val_a.encode("utf-8"), val_b.encode("utf-8"))
