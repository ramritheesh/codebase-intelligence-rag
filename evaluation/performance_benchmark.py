"""Performance benchmark measuring indexing throughput, storage overhead, and query latency breakdown.

Measures:
1. Indexing Throughput: files/sec, chunks/sec, lines/sec, bytes/sec.
2. Storage Overhead: raw repository size vs SQLite database size (with table breakdown).
3. Query Latency Breakdown: Keyword vs Vector vs Fusion vs Ollama generation.
4. Cold Start vs Warm Runs: Quantifies torch/embedder model initialization vs steady state.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.generation.answer_engine import AnswerEngine
from src.generation.ollama_client import OllamaClient
from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid import HybridRetriever


def get_directory_size(path: Path) -> int:
    """Calculate total size of code files in directory."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            if f.endswith(".py") or f.endswith(".md") or f.endswith(".txt"):
                p = Path(root) / f
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    return total


def count_lines_in_directory(path: Path) -> int:
    """Count total lines of code in directory."""
    total_lines = 0
    for root, _, files in os.walk(path):
        for f in files:
            if f.endswith(".py") or f.endswith(".md"):
                p = Path(root) / f
                try:
                    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                        total_lines += sum(1 for _ in fh)
                except OSError:
                    pass
    return total_lines


def run_performance_benchmark(
    repo_path: Optional[Path] = None,
    warm_iterations: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute practical performance measurements for indexing, storage, and latency."""
    if repo_path is None:
        repo_path = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "benchmark_repo"

    raw_bytes = get_directory_size(repo_path)
    raw_lines = count_lines_in_directory(repo_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "perf_benchmark.db"
        
        # ---------------------------------------------------------
        # 1. Indexing Throughput Measurement
        # ---------------------------------------------------------
        t_index_start = time.perf_counter()
        with MetadataDB(db_path=db_path) as db:
            mgr = IndexManager(db=db, auto_embed=True)
            pipeline = IngestionPipeline(repo_root=repo_path, index_manager=mgr)
            report = pipeline.run()
        indexing_time = time.perf_counter() - t_index_start

        files_indexed = report.files_indexed
        chunks_indexed = report.total_chunks
        files_per_sec = files_indexed / indexing_time if indexing_time > 0 else 0.0
        chunks_per_sec = chunks_indexed / indexing_time if indexing_time > 0 else 0.0
        lines_per_sec = raw_lines / indexing_time if indexing_time > 0 else 0.0
        kb_per_sec = (raw_bytes / 1024.0) / indexing_time if indexing_time > 0 else 0.0

        # ---------------------------------------------------------
        # 2. Storage Overhead Measurement
        # ---------------------------------------------------------
        db_file_bytes = db_path.stat().st_size
        storage_ratio = (db_file_bytes / raw_bytes) if raw_bytes > 0 else 0.0

        # Query database table sizes
        with MetadataDB(db_path=db_path) as db:
            cur = db.conn.cursor()
            cur.execute("SELECT COUNT(*) FROM files")
            file_rows = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunks")
            chunk_rows = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunk_embeddings")
            embed_rows = cur.fetchone()[0]

            # Vector blob size: 384 dimensions * 4 bytes (float32) = 1,536 bytes per chunk
            vector_storage_bytes = embed_rows * 1536

            # ---------------------------------------------------------
            # 3. Query Latency Breakdown & Warm-up Measurement
            # ---------------------------------------------------------
            retriever = HybridRetriever(db=db)
            test_query = "Where and how is token expiration validated?"

            # Cold start query (includes PyTorch / Transformer initialization)
            t_cold_kw = time.perf_counter()
            retriever.search_keyword(test_query, top_k=3)
            cold_kw_ms = (time.perf_counter() - t_cold_kw) * 1000

            t_cold_vec = time.perf_counter()
            retriever.search_vector(test_query, top_k=3)
            cold_vec_ms = (time.perf_counter() - t_cold_vec) * 1000

            t_cold_hyb = time.perf_counter()
            retriever.search(test_query, top_k=3)
            cold_hyb_ms = (time.perf_counter() - t_cold_hyb) * 1000

            # Warm runs: Repeat over multiple iterations and average
            warm_kw_times: List[float] = []
            warm_vec_times: List[float] = []
            warm_hyb_times: List[float] = []

            for _ in range(warm_iterations):
                t0 = time.perf_counter()
                retriever.search_keyword(test_query, top_k=3)
                warm_kw_times.append((time.perf_counter() - t0) * 1000)

                t1 = time.perf_counter()
                retriever.search_vector(test_query, top_k=3)
                warm_vec_times.append((time.perf_counter() - t1) * 1000)

                t2 = time.perf_counter()
                retriever.search(test_query, top_k=3)
                warm_hyb_times.append((time.perf_counter() - t2) * 1000)

            avg_warm_kw_ms = sum(warm_kw_times) / len(warm_kw_times)
            avg_warm_vec_ms = sum(warm_vec_times) / len(warm_vec_times)
            avg_warm_hyb_ms = sum(warm_hyb_times) / len(warm_hyb_times)
            # Fusion overhead is hybrid time minus (keyword + vector time)
            fusion_overhead_ms = max(0.0, avg_warm_hyb_ms - (avg_warm_kw_ms + avg_warm_vec_ms))

            # Optional local Ollama inference check
            client = OllamaClient()
            ollama_available = client.is_available()
            ollama_generation_time_s: Optional[float] = None
            if ollama_available:
                try:
                    engine = AnswerEngine(retriever=retriever, ollama_client=client)
                    t_gen = time.perf_counter()
                    ans = engine.answer_question(test_query, top_k=3)
                    ollama_generation_time_s = time.perf_counter() - t_gen
                except Exception:
                    ollama_generation_time_s = None

        perf_results = {
            "indexing": {
                "files_indexed": files_indexed,
                "chunks_indexed": chunks_indexed,
                "source_lines": raw_lines,
                "source_bytes": raw_bytes,
                "duration_seconds": round(indexing_time, 3),
                "files_per_sec": round(files_per_sec, 2),
                "chunks_per_sec": round(chunks_per_sec, 2),
                "lines_per_sec": round(lines_per_sec, 2),
                "throughput_kb_per_sec": round(kb_per_sec, 2),
            },
            "storage": {
                "raw_repo_bytes": raw_bytes,
                "sqlite_db_bytes": db_file_bytes,
                "storage_overhead_ratio": round(storage_ratio, 2),
                "vector_blob_bytes": vector_storage_bytes,
                "file_records_count": file_rows,
                "chunk_records_count": chunk_rows,
            },
            "latency": {
                "warm_iterations": warm_iterations,
                "cold_start_ms": {
                    "keyword": round(cold_kw_ms, 2),
                    "vector": round(cold_vec_ms, 2),
                    "hybrid": round(cold_hyb_ms, 2),
                },
                "warm_average_ms": {
                    "keyword": round(avg_warm_kw_ms, 2),
                    "vector": round(avg_warm_vec_ms, 2),
                    "hybrid_total": round(avg_warm_hyb_ms, 2),
                    "fusion_overhead": round(fusion_overhead_ms, 2),
                },
                "ollama_available": ollama_available,
                "ollama_generation_time_seconds": (
                    round(ollama_generation_time_s, 2)
                    if ollama_generation_time_s is not None
                    else None
                ),
            },
        }

        if verbose:
            print("=" * 80)
            print("               PRACTICAL SYSTEM PERFORMANCE BENCHMARK")
            print("=" * 80)
            print("1. INDEXING THROUGHPUT:")
            print(f"   Repository Path:        {repo_path}")
            print(f"   Files Indexed:          {files_indexed} files")
            print(f"   Chunks Generated:       {chunks_indexed} chunks")
            print(f"   Lines of Code:          {raw_lines} lines")
            print(f"   Source Size:            {raw_bytes / 1024.0:.2f} KB")
            print(f"   Total Wall-Clock Time:  {indexing_time:.3f}s")
            print(f"   Throughput:             {files_per_sec:.1f} files/sec | {lines_per_sec:.1f} lines/sec | {kb_per_sec:.1f} KB/s")
            print("-" * 80)
            print("2. STORAGE OVERHEAD:")
            print(f"   Raw Source Code:        {raw_bytes / 1024.0:.2f} KB ({raw_bytes:,} bytes)")
            print(f"   SQLite Database Size:   {db_file_bytes / 1024.0:.2f} KB ({db_file_bytes:,} bytes)")
            print(f"   Vector BLOBs Overhead:  {vector_storage_bytes / 1024.0:.2f} KB ({embed_rows} vectors * 1,536 B)")
            print(f"   Storage Overhead Ratio: {storage_ratio:.2f}x raw code size")
            print("-" * 80)
            print(f"3. QUERY LATENCY BREAKDOWN (Averaged over {warm_iterations} warm iterations):")
            print(f"   Cold Start (1st Run):   Keyword: {cold_kw_ms:.2f}ms | Vector (model load): {cold_vec_ms:.2f}ms | Hybrid: {cold_hyb_ms:.2f}ms")
            print(f"   Warm Keyword (FTS5):    {avg_warm_kw_ms:.2f} ms")
            print(f"   Warm Vector (MiniLM):   {avg_warm_vec_ms:.2f} ms")
            print(f"   Warm Hybrid RRF Total:  {avg_warm_hyb_ms:.2f} ms")
            if ollama_generation_time_s is not None:
                print(f"   Ollama LLM Generation:  {ollama_generation_time_s:.2f} s ({client.model})")
            print("=" * 80)

        return perf_results


if __name__ == "__main__":
    run_performance_benchmark()
