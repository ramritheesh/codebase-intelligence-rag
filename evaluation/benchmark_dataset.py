"""Ground-truth benchmark dataset for retrieval evaluation.

Includes 15 queries spanning exact symbols, identifiers, behavior-based semantic search,
module relationships, and negative/out-of-scope queries.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class BenchmarkQuery(BaseModel):
    query_id: str
    query: str
    category: str  # exact_symbol, identifier, behavior_semantic, module_rel, negative
    expected_files: List[str]
    expected_symbols: List[str]
    is_negative: bool = False
    description: str


BENCHMARK_QUERIES: List[BenchmarkQuery] = [
    # --- Category 1: Finding an exact function or class ---
    BenchmarkQuery(
        query_id="q01",
        query="Where is the TokenValidator class defined?",
        category="exact_symbol",
        expected_files=["auth/token_service.py"],
        expected_symbols=["TokenValidator"],
        is_negative=False,
        description="Exact class lookup",
    ),
    BenchmarkQuery(
        query_id="q02",
        query="Which function defines constant_time_compare?",
        category="exact_symbol",
        expected_files=["utils/crypto.py"],
        expected_symbols=["constant_time_compare"],
        is_negative=False,
        description="Exact function name lookup",
    ),
    BenchmarkQuery(
        query_id="q03",
        query="Where is the UserRepository class implemented?",
        category="exact_symbol",
        expected_files=["models/user.py"],
        expected_symbols=["UserRepository"],
        is_negative=False,
        description="Repository class lookup",
    ),

    # --- Category 2: Locating a specific identifier ---
    BenchmarkQuery(
        query_id="q04",
        query="ACCESS_TOKEN_EXPIRE_MINUTES setting",
        category="identifier",
        expected_files=["config/settings.py"],
        expected_symbols=["AppSettings"],
        is_negative=False,
        description="Configuration constant identifier",
    ),
    BenchmarkQuery(
        query_id="q05",
        query="extract_bearer_token implementation",
        category="identifier",
        expected_files=["auth/token_service.py"],
        expected_symbols=["extract_bearer_token"],
        is_negative=False,
        description="Helper function identifier",
    ),
    BenchmarkQuery(
        query_id="q06",
        query="init_sqlite_engine connection setup",
        category="identifier",
        expected_files=["db/connection.py"],
        expected_symbols=["init_sqlite_engine"],
        is_negative=False,
        description="Database engine initialization identifier",
    ),

    # --- Category 3: Finding code by behavior rather than identifier ---
    BenchmarkQuery(
        query_id="q07",
        query="How are user passwords securely hashed and salted?",
        category="behavior_semantic",
        expected_files=["utils/crypto.py"],
        expected_symbols=["hash_password"],
        is_negative=False,
        description="Behavioral query for password hashing without mentioning PBKDF2 directly",
    ),
    BenchmarkQuery(
        query_id="q08",
        query="How does the system acquire and release database connections in a pool?",
        category="behavior_semantic",
        expected_files=["db/connection.py"],
        expected_symbols=["DatabasePool", "DatabasePool.get_connection", "DatabasePool.release_connection"],
        is_negative=False,
        description="Behavioral query for connection pool management",
    ),
    BenchmarkQuery(
        query_id="q09",
        query="Where are incoming HTTP authentication requests handled and routed?",
        category="behavior_semantic",
        expected_files=["api/routes.py"],
        expected_symbols=["login_endpoint", "register_user_endpoint"],
        is_negative=False,
        description="Behavioral query for authentication endpoint routing",
    ),
    BenchmarkQuery(
        query_id="q10",
        query="How does the system verify expiration and signature of tokens?",
        category="behavior_semantic",
        expected_files=["auth/token_service.py"],
        expected_symbols=["TokenValidator.validate_jwt_token", "TokenValidator"],
        is_negative=False,
        description="Behavioral query for token validation logic",
    ),

    # --- Category 4: Finding related modules ---
    BenchmarkQuery(
        query_id="q11",
        query="Which module handles user database persistence and email lookups?",
        category="module_rel",
        expected_files=["models/user.py"],
        expected_symbols=["UserRepository", "UserRepository.find_by_email"],
        is_negative=False,
        description="Module identification for database persistence",
    ),
    BenchmarkQuery(
        query_id="q12",
        query="Which file contains application configuration and environment constants?",
        category="module_rel",
        expected_files=["config/settings.py"],
        expected_symbols=["AppSettings"],
        is_negative=False,
        description="Module identification for application configuration",
    ),

    # --- Category 5: Returning no relevant result when appropriate (Negative) ---
    BenchmarkQuery(
        query_id="q13",
        query="How is Redis cache connection pooling configured?",
        category="negative",
        expected_files=[],
        expected_symbols=[],
        is_negative=True,
        description="Negative query: Redis is not implemented in this repo",
    ),
    BenchmarkQuery(
        query_id="q14",
        query="Where is the Stripe payment webhook processed?",
        category="negative",
        expected_files=[],
        expected_symbols=[],
        is_negative=True,
        description="Negative query: Stripe payment is not implemented in this repo",
    ),
    BenchmarkQuery(
        query_id="q15",
        query="How are Docker Kubernetes clusters deployed?",
        category="negative",
        expected_files=[],
        expected_symbols=[],
        is_negative=True,
        description="Negative query: Kubernetes is not present in this repo",
    ),
]
