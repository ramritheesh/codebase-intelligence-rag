"""User data model and repository persistence operations."""

from dataclasses import dataclass
from typing import Optional
import sqlite3


@dataclass
class UserRecord:
    """User account entity."""
    user_id: int
    email: str
    password_hash: str
    is_active: bool = True


class UserRepository:
    """Handles CRUD persistence operations for UserRecord entities in SQLite."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def find_by_email(self, email: str) -> Optional[UserRecord]:
        """Lookup a user record by unique email address."""
        cursor = self.conn.execute(
            "SELECT user_id, email, password_hash, is_active FROM users WHERE email = ?",
            (email.lower(),),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return UserRecord(
            user_id=row[0],
            email=row[1],
            password_hash=row[2],
            is_active=bool(row[3]),
        )

    def create_user(self, email: str, password_hash: str) -> UserRecord:
        """Insert a newly registered user account into the database."""
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                (email.lower(), password_hash),
            )
            user_id = cursor.lastrowid
        return UserRecord(user_id=user_id, email=email, password_hash=password_hash)
