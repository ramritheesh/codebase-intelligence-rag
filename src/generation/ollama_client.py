"""HTTP client for local Ollama inference service."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional
import httpx

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:0.5b"


class OllamaError(Exception):
    """Base exception for Ollama client errors."""
    pass


class OllamaConnectionError(OllamaError):
    """Raised when Ollama daemon is unreachable or down."""
    pass


class OllamaTimeoutError(OllamaError):
    """Raised when Ollama inference times out."""
    pass


class OllamaModelError(OllamaError):
    """Raised when Ollama returns an HTTP error or model execution fails."""
    pass


class OllamaClient:
    """Resilient HTTP client for interacting with a local Ollama instance."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = 45.0,
        http_client: Optional[httpx.Client] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._client = http_client or httpx.Client(timeout=self.timeout_seconds)

    def is_available(self) -> bool:
        """Check whether the local Ollama daemon is active and responsive."""
        try:
            resp = self._client.get(f"{self.base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException, OSError):
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Send a completion prompt to Ollama with deterministic parameters.
        
        Args:
            prompt: User/context prompt text.
            system_prompt: Optional system instruction.
            options: Optional inference parameters (temperature, seed, etc.).
            
        Returns:
            The raw text string response from the model.
        """
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,  # Deterministic output for 0.5B model
                "seed": 42,
                "top_p": 0.9,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt
        if options:
            payload["options"].update(options)

        url = f"{self.base_url}/api/generate"

        try:
            response = self._client.post(url, json=payload, timeout=self.timeout_seconds)
        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Ensure the Ollama service is active ('ollama serve'). Details: {e}"
            ) from e
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(
                f"Ollama inference timed out after {self.timeout_seconds}s. Details: {e}"
            ) from e
        except Exception as e:
            raise OllamaError(f"Unexpected network error communicating with Ollama: {e}") from e

        if response.status_code != 200:
            raise OllamaModelError(
                f"Ollama returned HTTP status {response.status_code}: {response.text}"
            )

        try:
            data = response.json()
            return data.get("response", "").strip()
        except Exception as e:
            raise OllamaModelError(f"Failed to decode JSON response from Ollama: {e}") from e

    def close(self) -> None:
        """Close underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
