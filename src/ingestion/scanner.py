"""Repository file scanner with .gitignore compliance, binary exclusion, and secret detection."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

from src.ingestion.secret_detector import is_secret_path

# Standard directories that must never be traversed
DEFAULT_IGNORED_DIRS: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".egg-info",
    ".tox",
    ".idea",
    ".vscode",
    ".coverage",
    "htmlcov",
    ".chroma",
    ".cache",
}

# Standard binary, archive, or non-text extensions to exclude
IGNORED_EXTENSIONS: Set[str] = {
    # Compiled & Binaries
    ".pyc", ".pyo", ".pyd", ".so", ".dylib", ".dll", ".exe", ".bin", ".o", ".a",
    # Archives & Packages
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".whl", ".egg",
    # Images
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".bmp", ".tiff", ".svg",
    # Audio & Video
    ".mp3", ".wav", ".ogg", ".flac", ".mp4", ".mov", ".avi", ".mkv", ".webm",
    # Fonts
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    # Database & Lock files
    ".db", ".sqlite", ".sqlite3",
    # Documents
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
}

# Mapping of file extensions to canonical language identifiers
EXTENSION_LANGUAGE_MAP: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".sql": "sql",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".txt": "text",
}


@dataclass
class ScannedFile:
    """Represents a validated, readable source file ready for chunking."""
    relative_path: str
    absolute_path: Path
    file_hash: str
    file_size_bytes: int
    language: str


class GitIgnoreRule:
    """Represents a single parsed line from a .gitignore file."""
    def __init__(self, pattern: str, base_dir: Path):
        self.negation = pattern.startswith("!")
        if self.negation:
            pattern = pattern[1:]
        self.directory_only = pattern.endswith("/")
        if self.directory_only:
            pattern = pattern[:-1]
        self.base_dir = base_dir
        self.pattern = pattern
        # Determine if pattern contains a slash (anchored relative to base_dir)
        self.anchored = "/" in pattern

    def matches(self, rel_path: str, is_dir: bool) -> bool:
        """Check if relative path matches this rule."""
        if self.directory_only and not is_dir:
            return False

        if not self.anchored:
            # Pattern matches any filename in hierarchy (e.g. *.log matches a/b/foo.log)
            filename = Path(rel_path).name
            return fnmatch.fnmatch(filename, self.pattern) or fnmatch.fnmatch(rel_path, self.pattern)
        else:
            # Pattern is anchored relative to where .gitignore lives
            clean_pat = self.pattern.lstrip("/")
            return fnmatch.fnmatch(rel_path, clean_pat) or fnmatch.fnmatch(rel_path, f"*{clean_pat}")


class GitIgnoreMatcher:
    """Parses and evaluates .gitignore files in a repository tree."""
    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.rules: List[GitIgnoreRule] = []
        self._load_root_gitignore()

    def _load_root_gitignore(self) -> None:
        root_gitignore = self.repo_root / ".gitignore"
        if root_gitignore.is_file():
            self.load_gitignore_file(root_gitignore)

    def load_gitignore_file(self, gitignore_path: Path) -> None:
        try:
            with open(gitignore_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    self.rules.append(GitIgnoreRule(stripped, gitignore_path.parent))
        except OSError:
            pass

    def is_ignored(self, relative_path: str, is_dir: bool = False) -> bool:
        """Determine if relative path is ignored under current gitignore rules."""
        ignored = False
        norm_path = relative_path.replace("\\", "/").strip("/")
        for rule in self.rules:
            if rule.matches(norm_path, is_dir):
                ignored = not rule.negation
        return ignored


class RepositoryScanner:
    """Read-only scanner that traverses a repository, respects ignores, and isolates candidate source files."""

    def __init__(
        self,
        repo_root: Path | str,
        max_file_size_bytes: int = 512_000,  # 500 KB max file size
        custom_ignore_dirs: Optional[Set[str]] = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        if not self.repo_root.is_dir():
            raise ValueError(f"Repository path does not exist or is not a directory: {self.repo_root}")

        self.max_file_size_bytes = max_file_size_bytes
        self.ignored_dirs = set(DEFAULT_IGNORED_DIRS)
        if custom_ignore_dirs:
            self.ignored_dirs.update(custom_ignore_dirs)

        self.gitignore = GitIgnoreMatcher(self.repo_root)

    def compute_file_hash(self, path: Path) -> str:
        """Calculate deterministic SHA-256 hash of file contents."""
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def detect_language(self, path: Path) -> str:
        """Detect language from file extension or return 'text'."""
        ext = path.suffix.lower()
        return EXTENSION_LANGUAGE_MAP.get(ext, "text")

    def is_text_file(self, path: Path) -> bool:
        """Check if file can be decoded as text, avoiding binary files."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                f.read(1024)
            return True
        except (UnicodeDecodeError, OSError):
            return False

    def scan(self) -> Tuple[List[ScannedFile], Dict[str, int], List[str]]:
        """Execute read-only repository scan.
        
        Returns:
            Tuple of:
            - List of ScannedFile objects that passed all filters.
            - Metrics dict (ignored_count, secret_count, oversized_count, binary_count).
            - List of skipped file reason summaries.
        """
        valid_files: List[ScannedFile] = []
        metrics = {
            "scanned": 0,
            "valid": 0,
            "ignored": 0,
            "secret": 0,
            "oversized": 0,
            "binary": 0,
        }
        reasons: List[str] = []

        for root, dirs, files in os.walk(self.repo_root, topdown=True, followlinks=False):
            root_path = Path(root)

            # Filter out ignored directories in-place to prevent traversing down their subtrees
            dirs[:] = [
                d for d in dirs
                if d not in self.ignored_dirs
                and not self.gitignore.is_ignored(
                    str((root_path / d).relative_to(self.repo_root)), is_dir=True
                )
            ]

            for file_name in files:
                metrics["scanned"] += 1
                full_path = root_path / file_name

                # Verify file does not escape repo root (symlink security)
                try:
                    resolved_file = full_path.resolve()
                    if not resolved_file.is_relative_to(self.repo_root):
                        metrics["ignored"] += 1
                        reasons.append(f"Symlink escapes repo root: {file_name}")
                        continue
                except (OSError, RuntimeError):
                    metrics["ignored"] += 1
                    continue

                rel_path = str(full_path.relative_to(self.repo_root)).replace("\\", "/")

                # 1. Check secret file patterns
                if is_secret_path(rel_path):
                    metrics["secret"] += 1
                    reasons.append(f"Excluded secret file: {rel_path}")
                    continue

                # 2. Check gitignore rules
                if self.gitignore.is_ignored(rel_path, is_dir=False):
                    metrics["ignored"] += 1
                    reasons.append(f"Excluded by .gitignore: {rel_path}")
                    continue

                # 3. Check binary file extensions
                if full_path.suffix.lower() in IGNORED_EXTENSIONS:
                    metrics["binary"] += 1
                    reasons.append(f"Excluded binary extension: {rel_path}")
                    continue

                # 4. Check file size limits
                try:
                    size = full_path.stat().st_size
                except OSError:
                    continue

                if size == 0:
                    # Empty file - skip chunking
                    metrics["ignored"] += 1
                    continue

                if size > self.max_file_size_bytes:
                    metrics["oversized"] += 1
                    reasons.append(f"Excluded oversized file ({size} bytes > {self.max_file_size_bytes}): {rel_path}")
                    continue

                # 5. Check if decodeable text
                if not self.is_text_file(full_path):
                    metrics["binary"] += 1
                    reasons.append(f"Excluded non-UTF8/binary file: {rel_path}")
                    continue

                # File is valid
                file_hash = self.compute_file_hash(full_path)
                language = self.detect_language(full_path)

                valid_files.append(
                    ScannedFile(
                        relative_path=rel_path,
                        absolute_path=full_path,
                        file_hash=file_hash,
                        file_size_bytes=size,
                        language=language,
                    )
                )
                metrics["valid"] += 1

        # Sort files deterministically by relative path
        valid_files.sort(key=lambda x: x.relative_path)
        return valid_files, metrics, reasons
