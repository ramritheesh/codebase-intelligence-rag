"""Database connection pooling and SQLite engine management."""

import queue
import sqlite3
from typing import Optional


def init_sqlite_engine(db_path: str) -> sqlite3.Connection:
    """Initialize a direct SQLite connection with WAL mode enabled."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


class DatabasePool:
    """Thread-safe connection pool for SQLite database connections."""

    def __init__(self, db_path: str, max_connections: int = 5):
        self.db_path = db_path
        self.max_connections = max_connections
        self._pool: queue.Queue = queue.Queue(maxsize=max_connections)
        self._populate_pool()

    def _populate_pool(self) -> None:
        for _ in range(self.max_connections):
            conn = init_sqlite_engine(self.db_path)
            self._pool.put(conn)

    def get_connection(self) -> sqlite3.Connection:
        """Acquire an active database connection from the pool."""
        return self._pool.get(timeout=5.0)

    def release_connection(self, conn: sqlite3.Connection) -> None:
        """Release a database connection back to the active pool."""
        self._pool.put(conn)
