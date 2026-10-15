"""Unit tests for secret detector and sanitizer."""

import unittest
from src.ingestion.secret_detector import (
    contains_sensitive_content,
    is_secret_path,
    sanitize_content,
)


class TestSecretDetector(unittest.TestCase):
    """Verify secret file pattern and credential content matching."""

    def test_secret_filenames(self):
        """Secret filenames like .env, id_rsa, .pem must be recognized."""
        self.assertTrue(is_secret_path(".env"))
        self.assertTrue(is_secret_path(".env.local"))
        self.assertTrue(is_secret_path(".env.production"))
        self.assertTrue(is_secret_path("config/id_rsa"))
        self.assertTrue(is_secret_path("certs/server.pem"))
        self.assertTrue(is_secret_path("certs/key.key"))
        self.assertTrue(is_secret_path("secrets/credentials.json"))
        self.assertTrue(is_secret_path(".aws/credentials"))
        self.assertTrue(is_secret_path(".ssh/id_ed25519"))

    def test_innocuous_filenames(self):
        """Regular code and documentation files must not be flagged."""
        self.assertFalse(is_secret_path("main.py"))
        self.assertFalse(is_secret_path("src/auth/service.py"))
        self.assertFalse(is_secret_path("README.md"))
        self.assertFalse(is_secret_path("config/settings.py"))
        self.assertFalse(is_secret_path("environment_manager.py"))

    def test_sensitive_content_patterns(self):
        """Content containing API tokens or private keys must be detected."""
        aws_text = "s3_client = boto3.client('s3', aws_access_key_id='AKIAIOSFODNN7EXAMPLE')"
        gh_text = "token = 'ghp_1234567890abcdefghijklmnopqrstuvwxyz'"
        pk_text = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0...\n-----END RSA PRIVATE KEY-----"

        self.assertTrue(contains_sensitive_content(aws_text))
        self.assertTrue(contains_sensitive_content(gh_text))
        self.assertTrue(contains_sensitive_content(pk_text))
        self.assertFalse(contains_sensitive_content("def add(a, b): return a + b"))

    def test_sanitize_content(self):
        """Secrets must be redacted in-place without deleting non-sensitive lines."""
        raw = "key = 'AKIAIOSFODNN7EXAMPLE'\nprint('ready')"
        sanitized = sanitize_content(raw)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", sanitized)
        self.assertIn("[REDACTED_AWS_KEY]", sanitized)
        self.assertIn("print('ready')", sanitized)


if __name__ == "__main__":
    unittest.main()
