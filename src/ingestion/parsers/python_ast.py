"""Syntax-aware Python code parser using Python's standard library AST module.

Extracts functions, classes, methods, docstrings, decorators, and line boundaries
with exact line-number preservation and zero external C-extension dependencies.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Set, Tuple

from src.ingestion.models import CodeChunk
from src.ingestion.parsers.base import BaseParser
from src.ingestion.parsers.fallback import FallbackChunker
from src.ingestion.secret_detector import sanitize_content


class PythonASTParser(BaseParser):
    """Parses Python source code into syntax-aware CodeChunk objects using AST."""

    def __init__(self, fallback_chunker: Optional[FallbackChunker] = None):
        self.fallback = fallback_chunker or FallbackChunker()

    def parse(self, content: str, file_path: str, file_hash: str) -> List[CodeChunk]:
        """Parse Python source code.
        
        If a SyntaxError occurs, seamlessly falls back to line-window chunking
        while recording the syntax error in chunk metadata.
        """
        clean_content = sanitize_content(content)
        lines = clean_content.splitlines()
        total_lines = len(lines)

        if total_lines == 0:
            return []

        try:
            tree = ast.parse(clean_content, filename=file_path)
        except SyntaxError as err:
            # Graceful fallback on syntax error
            error_reason = f"SyntaxError at line {err.lineno}: {err.msg}"
            return self.fallback.parse(
                content=clean_content,
                file_path=file_path,
                file_hash=file_hash,
                language="python",
                reason=error_reason,
            )

        chunks: List[CodeChunk] = []
        covered_lines: Set[int] = set()

        # 1. Extract module-level docstring and header if present
        module_doc = ast.get_docstring(tree)
        if module_doc:
            doc_node = tree.body[0]
            if isinstance(doc_node, ast.Expr) and isinstance(doc_node.value, ast.Constant):
                doc_start = doc_node.lineno
                doc_end = doc_node.end_lineno or doc_start
                doc_content = "\n".join(lines[doc_start - 1 : doc_end])
                chunks.append(
                    CodeChunk.create(
                        file_path=file_path,
                        start_line=doc_start,
                        end_line=doc_end,
                        content=doc_content,
                        language="python",
                        file_hash=file_hash,
                        symbol_name="module_docstring",
                        symbol_type="module_doc",
                        metadata={"docstring": module_doc},
                    )
                )
                for line_no in range(doc_start, doc_end + 1):
                    covered_lines.add(line_no)

        # 2. Traverse top-level nodes (classes, functions, statements)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_chunks, fn_lines = self._extract_function_chunk(
                    node, lines, file_path, file_hash, parent_class=None
                )
                chunks.extend(fn_chunks)
                covered_lines.update(fn_lines)

            elif isinstance(node, ast.ClassDef):
                cls_chunks, cls_lines = self._extract_class_chunks(
                    node, lines, file_path, file_hash
                )
                chunks.extend(cls_chunks)
                covered_lines.update(cls_lines)

        # 3. Capture substantial module-level code not covered by functions/classes
        # (e.g. configuration variables, top-level constants, main guards)
        top_level_gap_chunks = self._extract_uncovered_blocks(
            lines, covered_lines, file_path, file_hash
        )
        chunks.extend(top_level_gap_chunks)

        # If AST did not extract any chunks (e.g. only comments or empty file), use fallback
        if not chunks and total_lines > 0:
            return self.fallback.parse(
                content=clean_content,
                file_path=file_path,
                file_hash=file_hash,
                language="python",
            )

        # Sort chunks deterministically by start_line
        chunks.sort(key=lambda c: (c.start_line, c.end_line))
        return chunks

    def _get_node_start_line(self, node: ast.AST) -> int:
        """Get the true start line of a function/class including any decorators."""
        start_line = getattr(node, "lineno", 1)
        if hasattr(node, "decorator_list") and node.decorator_list:
            dec_lines = [d.lineno for d in node.decorator_list if hasattr(d, "lineno")]
            if dec_lines:
                start_line = min(dec_lines)
        return start_line

    def _extract_function_chunk(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        lines: List[str],
        file_path: str,
        file_hash: str,
        parent_class: Optional[str] = None,
    ) -> Tuple[List[CodeChunk], Set[int]]:
        """Extract a single function or method chunk."""
        start_line = self._get_node_start_line(node)
        end_line = getattr(node, "end_lineno", getattr(node, "lineno", start_line))
        
        # Clamp to file boundary
        end_line = min(end_line, len(lines))
        start_line = max(1, min(start_line, end_line))

        fn_name = node.name
        is_async = isinstance(node, ast.AsyncFunctionDef)
        symbol_name = f"{parent_class}.{fn_name}" if parent_class else fn_name
        symbol_type = "method" if parent_class else "function"

        # Parameters
        params = [arg.arg for arg in node.args.args]
        docstring = ast.get_docstring(node)

        # Decorator names
        decorators: List[str] = []
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name):
                decorators.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                decorators.append(f"{getattr(dec.value, 'id', '')}.{dec.attr}")
            elif isinstance(dec, ast.Call):
                if isinstance(dec.func, ast.Name):
                    decorators.append(dec.func.id)
                elif isinstance(dec.func, ast.Attribute):
                    decorators.append(f"{getattr(dec.func.value, 'id', '')}.{dec.func.attr}")

        content = "\n".join(lines[start_line - 1 : end_line])

        chunk = CodeChunk.create(
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            content=content,
            language="python",
            file_hash=file_hash,
            symbol_name=symbol_name,
            symbol_type=symbol_type,
            parent_symbol=parent_class,
            metadata={
                "parameters": params,
                "is_async": is_async,
                "decorators": decorators,
                "docstring": docstring or "",
            },
        )

        covered = set(range(start_line, end_line + 1))
        return [chunk], covered

    def _extract_class_chunks(
        self,
        node: ast.ClassDef,
        lines: List[str],
        file_path: str,
        file_hash: str,
    ) -> Tuple[List[CodeChunk], Set[int]]:
        """Extract a class summary chunk and separate chunks for its methods."""
        chunks: List[CodeChunk] = []
        all_covered: Set[int] = set()

        cls_start = self._get_node_start_line(node)
        cls_end = getattr(node, "end_lineno", getattr(node, "lineno", cls_start))
        cls_end = min(cls_end, len(lines))
        cls_name = node.name
        docstring = ast.get_docstring(node)

        # Base classes
        bases: List[str] = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                bases.append(f"{getattr(base.value, 'id', '')}.{base.attr}")

        # Decorators
        decorators = [
            d.id for d in node.decorator_list if isinstance(d, ast.Name)
        ]

        # First, extract each method as its own distinct chunk
        method_lines: Set[int] = set()
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                m_chunks, m_lines = self._extract_function_chunk(
                    item, lines, file_path, file_hash, parent_class=cls_name
                )
                chunks.extend(m_chunks)
                method_lines.update(m_lines)
                all_covered.update(m_lines)

        # For the class overview chunk:
        # If class has methods, the class overview chunk covers from the class declaration
        # up to the start of the first method (or docstring/attributes), giving a concise class header.
        # If class has no methods (e.g. dataclass, model, exception), chunk covers entire class.
        if method_lines:
            header_end = min(method_lines) - 1
            if header_end < cls_start:
                header_end = cls_start
        else:
            header_end = cls_end

        header_content = "\n".join(lines[cls_start - 1 : header_end])
        class_chunk = CodeChunk.create(
            file_path=file_path,
            start_line=cls_start,
            end_line=header_end,
            content=header_content,
            language="python",
            file_hash=file_hash,
            symbol_name=cls_name,
            symbol_type="class",
            metadata={
                "bases": bases,
                "decorators": decorators,
                "docstring": docstring or "",
                "total_class_end_line": cls_end,
            },
        )
        chunks.append(class_chunk)
        all_covered.update(range(cls_start, header_end + 1))

        return chunks, all_covered

    def _extract_uncovered_blocks(
        self,
        lines: List[str],
        covered_lines: Set[int],
        file_path: str,
        file_hash: str,
        min_block_lines: int = 3,
    ) -> List[CodeChunk]:
        """Group consecutive uncovered non-blank lines into top-level block chunks."""
        chunks: List[CodeChunk] = []
        total_lines = len(lines)
        uncovered = [i for i in range(1, total_lines + 1) if i not in covered_lines]

        if not uncovered:
            return chunks

        # Group contiguous line ranges
        ranges: List[Tuple[int, int]] = []
        start = uncovered[0]
        prev = uncovered[0]

        for line_no in uncovered[1:]:
            if line_no == prev + 1:
                prev = line_no
            else:
                ranges.append((start, prev))
                start = line_no
                prev = line_no
        ranges.append((start, prev))

        block_idx = 1
        for r_start, r_end in ranges:
            block_lines = lines[r_start - 1 : r_end]
            # Check if block has non-trivial code (not just whitespace or single comments)
            non_empty = [ln for ln in block_lines if ln.strip() and not ln.strip().startswith("#")]
            if len(non_empty) >= min_block_lines or any("=" in ln or "import" in ln for ln in non_empty):
                content = "\n".join(block_lines)
                chunks.append(
                    CodeChunk.create(
                        file_path=file_path,
                        start_line=r_start,
                        end_line=r_end,
                        content=content,
                        language="python",
                        file_hash=file_hash,
                        symbol_name=f"module_block_{block_idx}",
                        symbol_type="block",
                    )
                )
                block_idx += 1

        return chunks
