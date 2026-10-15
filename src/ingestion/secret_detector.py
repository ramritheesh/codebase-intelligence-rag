"""Secret and credential detection module.

Prevents indexing environment files, private keys, authentication tokens,
and high-entropy credentials into repository storage or vector indices.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Pattern

# Exact filenames or glob patterns that must never be indexed
SECRET_FILENAME_PATTERNS: List[str] = [
    r"^\.env(\..+)?$",
    r"^.*\.pem$",
    r"^.*\.key$",
    r"^.*\.pkcs12$",
    r"^.*\.pfx$",
    r"^.*\.crt$",
    r"^id_rsa(\..+)?$",
    r"^id_dsa(\..+)?$",
    r"^id_ed25519(\..+)?$",
    r"^id_ecdsa(\..+)?$",
    r"^.*credentials\.json$",
    r"^.*client_secret.*\.json$",
    r"^.*token\.json$",
    r"^\.npmrc$",
    r"^\.pypirc$",
]

# Path segments indicating secret storage
SECRET_DIR_NAMES = {
    ".aws",
    ".ssh",
    ".gnupg",
    "secrets",
    ".secrets",
}

# Regex patterns for high-confidence tokens and credentials within file content
CONTENT_SECRET_PATTERNS: List[Pattern[str]] = [
    # AWS Access Key ID
    re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    # GitHub Personal Access Token (classic & fine-grained)
    re.compile(r"\b(gh[pousr]_[A-Za-z0-9_]{36,255})\b"),
    re.compile(r"\b(github_pat_[A-Za-z0-9_]{82})\b"),
    # Private Key blocks
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP |DSA )?PRIVATE KEY-----"),
    # Slack tokens
    re.compile(r"\b(xox[baprs]-[0-9a-zA-Z]{10,48})\b"),
    # Generic high-confidence assignment of secrets (e.g., api_key = "...", secret = '...')
    re.compile(
        r"""(?i)\b(api_key|apikey|secret_key|secretkey|auth_token|access_token|private_key|password)\s*[:=]\s*["']([A-Za-z0-9\-_+=/]{16,})["']"""
    ),
]


def is_secret_path(relative_path: str) -> bool:
    """Check if a relative file path matches known secret filenames or sensitive directories.
    
    Args:
        relative_path: Normalized path relative to repository root.
        
    Returns:
        True if the file should be excluded as a secret, False otherwise.
    """
    path_obj = Path(relative_path)
    
    # 1. Check directory segments
    for part in path_obj.parts[:-1]:
        if part.lower() in SECRET_DIR_NAMES:
            return True

    # 2. Check filename against secret patterns
    filename = path_obj.name.lower()
    for pattern in SECRET_FILENAME_PATTERNS:
        if re.match(pattern, filename, re.IGNORECASE):
            return True

    return False


def contains_sensitive_content(text: str) -> bool:
    """Check whether text content contains high-confidence secrets or tokens.
    
    Args:
        text: Raw source code string.
        
    Returns:
        True if any sensitive token pattern matches.
    """
    for pattern in CONTENT_SECRET_PATTERNS:
        if pattern.search(text):
            return True
    return False


def sanitize_content(text: str) -> str:
    """Redact high-confidence secret tokens from text before chunking/indexing.
    
    Replaces matched tokens with [REDACTED_SECRET] while preserving line structure.
    
    Args:
        text: Source code string.
        
    Returns:
        Sanitized source code.
    """
    sanitized = text
    # Mask private key blocks
    sanitized = re.sub(
        r"-----BEGIN (?:RSA |EC |OPENSSH |PGP |DSA )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH |PGP |DSA )?PRIVATE KEY-----",
        "[REDACTED_PRIVATE_KEY]",
        sanitized,
    )
    # Mask AWS keys
    sanitized = re.sub(r"\b(AKIA[0-9A-Z]{16})\b", "[REDACTED_AWS_KEY]", sanitized)
    # Mask GitHub tokens
    sanitized = re.sub(r"\b(gh[pousr]_[A-Za-z0-9_]{36,255})\b", "[REDACTED_GH_TOKEN]", sanitized)
    sanitized = re.sub(r"\b(github_pat_[A-Za-z0-9_]{82})\b", "[REDACTED_GH_TOKEN]", sanitized)
    # Mask Slack tokens
    sanitized = re.sub(r"\b(xox[baprs]-[0-9a-zA-Z]{10,48})\b", "[REDACTED_SLACK_TOKEN]", sanitized)
    
    return sanitized
