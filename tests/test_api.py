"""Comprehensive unit and integration tests for FastAPI backend and SPA endpoints."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.routes import AppState
from src.generation.answer_engine import AnswerEngine
from src.generation.models import AnswerStatus, Citation, GroundedAnswer
from src.generation.ollama_client import OllamaClient, OllamaConnectionError
from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.models import RetrievalMethod, SearchResult


class MockOllamaClientForAPI(OllamaClient):
    """Predictable mock Ollama client for testing API endpoints."""

    def __init__(self, should_fail: bool = False):
        super().__init__()
        self.should_fail = should_fail
        self.generate_calls = 0

    def is_available(self) -> bool:
        return not self.should_fail

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        if self.should_fail:
            raise OllamaConnectionError("Mocked connection failure")
        self.generate_calls += 1
        return (
            "The TokenValidator inspects JWT authorization headers and checks expiry. "
            "[auth/validator.py:10-25]"
        )


class TestAPIEndpoints(unittest.TestCase):
    """Test suite covering health, status, indexing, search, Q&A, and security."""

    @classmethod
    def setUpClass(cls):
        cls.fixture_repo = Path(__file__).parent / "fixtures" / "benchmark_repo"

    def setUp(self):
        # Create an isolated temporary SQLite database for each test
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_api.db"
        
        self.embedder = LocalEmbedder.get_instance()
        self.mock_ollama = MockOllamaClientForAPI()

        # Build AppState with pre-indexed fixture repo
        self.state = AppState(
            db_path=self.db_path,
            embedder=self.embedder,
            ollama_client=self.mock_ollama,
        )
        self.db = self.state.db

        # Index fixture repo
        pipeline = IngestionPipeline(
            repo_root=self.fixture_repo,
            index_manager=self.state.index_manager,
        )
        pipeline.run()
        self.state.indexed_repo_path = str(self.fixture_repo)

        # Create FastAPI app and TestClient
        self.app = create_app(rag_state=self.state)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.state.db.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_health_endpoint(self):
        """GET /health must return status ok, version, and dependency states."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["version"], "0.1.0")
        self.assertTrue(data["ollama"]["available"])
        self.assertTrue(data["database"]["connected"])
        self.assertTrue(data["database"]["fts5_available"])
        self.assertGreater(data["database"]["file_count"], 0)
        self.assertEqual(data["embedder"]["dimension"], 384)

        # Also verify /api/health alias
        api_res = self.client.get("/api/health")
        self.assertEqual(api_res.status_code, 200)
        self.assertEqual(api_res.json()["status"], "ok")

    def test_status_endpoint(self):
        """GET /status must return repository tracking metrics and language breakdown."""
        response = self.client.get("/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["indexed"])
        self.assertEqual(data["repository_path"], str(self.fixture_repo))
        self.assertGreater(data["total_files"], 0)
        self.assertGreater(data["total_chunks"], 0)
        self.assertIn("python", data["languages"])

    def test_search_keyword(self):
        """POST /search with mode=keyword must return exact keyword matches."""
        payload = {
            "query": "TokenValidator",
            "mode": "keyword",
            "top_k": 3,
        }
        response = self.client.post("/search", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["mode"], "keyword")
        self.assertGreater(data["total_results"], 0)
        top_match = data["results"][0]
        self.assertIn("token_service.py", top_match["file_path"])
        self.assertEqual(top_match["method"], "keyword")

    def test_search_vector(self):
        """POST /search with mode=vector must return semantically relevant chunks."""
        payload = {
            "query": "validate authentication token",
            "mode": "vector",
            "top_k": 3,
        }
        response = self.client.post("/search", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["mode"], "vector")
        self.assertGreater(data["total_results"], 0)
        self.assertEqual(data["results"][0]["method"], "vector")

    def test_search_hybrid(self):
        """POST /search with mode=hybrid must execute RRF fusion."""
        payload = {
            "query": "TokenValidator decode token",
            "mode": "hybrid",
            "top_k": 5,
        }
        response = self.client.post("/search", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["mode"], "hybrid")
        self.assertGreater(data["total_results"], 0)
        self.assertEqual(data["results"][0]["method"], "hybrid")

    def test_search_empty_query(self):
        """POST /search with empty or whitespace query must return 0 results safely."""
        response = self.client.post("/search", json={"query": "   ", "mode": "hybrid"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total_results"], 0)
        self.assertEqual(data["results"], [])

    def test_ask_answerable_question(self):
        """POST /ask for answerable question returns grounded response with citations."""
        payload = {
            "question": "How does TokenValidator validate JWT tokens?",
            "top_k": 4,
        }
        response = self.client.post("/ask", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "answered")
        self.assertIn("TokenValidator", data["answer"])
        self.assertFalse(data["factually_verified"])  # Infallibility must be False
        self.assertGreater(len(data["retrieved_evidence"]), 0)

    def test_ask_unanswerable_question_abstained(self):
        """POST /ask for unsupported question must trigger deterministic abstention."""
        payload = {
            "question": "How do I deploy Kubernetes pods using Helm charts?",
            "top_k": 4,
        }
        response = self.client.post("/ask", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "abstained")
        self.assertIsNotNone(data["abstention_reason"])
        self.assertFalse(data["factually_verified"])

    def test_ask_service_unavailable(self):
        """POST /ask when Ollama is offline must gracefully return service_unavailable."""
        failing_mock = MockOllamaClientForAPI(should_fail=True)
        self.state.ollama_client = failing_mock
        self.state.answer_engine.ollama_client = failing_mock

        payload = {
            "question": "How does TokenValidator validate JWT tokens?",
            "top_k": 4,
        }
        response = self.client.post("/ask", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "service_unavailable")
        self.assertIn("unavailable", data["answer"].lower())

    def test_ask_empty_question(self):
        """POST /ask with empty question returns 400 Bad Request."""
        response = self.client.post("/ask", json={"question": "   "})
        self.assertEqual(response.status_code, 400)

    def test_index_valid_repository(self):
        """POST /index with a valid repository directory indexes files cleanly."""
        temp_repo = Path(self.temp_dir) / "sub_repo"
        temp_repo.mkdir()
        (temp_repo / "module.py").write_text("def hello_world():\n    return 'hello'\n")

        response = self.client.post("/index", json={"repo_path": str(temp_repo)})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "indexed")
        self.assertEqual(data["files_indexed"], 1)
        self.assertGreater(data["total_chunks"], 0)

    def test_index_security_path_validation(self):
        """POST /index must reject sensitive directories, files, and non-existent paths."""
        # Non-existent path
        res_non_exist = self.client.post("/index", json={"repo_path": "/path/does/not/exist/12345"})
        self.assertEqual(res_non_exist.status_code, 400)
        self.assertIn("does not exist", res_non_exist.json()["detail"])

        # Path is a file, not a directory
        file_path = self.fixture_repo / "auth" / "token_service.py"
        res_file = self.client.post("/index", json={"repo_path": str(file_path)})
        self.assertEqual(res_file.status_code, 400)
        self.assertIn("not a directory", res_file.json()["detail"])

        # Root directory /
        res_root = self.client.post("/index", json={"repo_path": "/"})
        self.assertEqual(res_root.status_code, 400)
        self.assertIn("strictly prohibited", res_root.json()["detail"])

        # Sensitive system directory /etc
        res_etc = self.client.post("/index", json={"repo_path": "/etc"})
        self.assertEqual(res_etc.status_code, 400)
        self.assertIn("forbidden", res_etc.json()["detail"])

    def test_static_files_served(self):
        """GET / must serve the single page application HTML."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Codebase Intelligence RAG", response.text)

        # Style CSS
        css_res = self.client.get("/static/style.css")
        self.assertEqual(css_res.status_code, 200)
        self.assertIn("--bg-primary", css_res.text)

        # App JS
        js_res = self.client.get("/static/app.js")
        self.assertEqual(js_res.status_code, 200)
        self.assertIn("DOMContentLoaded", js_res.text)


if __name__ == "__main__":
    unittest.main()
