"""Benchmark execution runner comparing Keyword, Dense Vector, and Hybrid retrieval."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.benchmark_dataset import BENCHMARK_QUERIES, BenchmarkQuery
from evaluation.metrics import compute_aggregate_metrics, evaluate_query_results
from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid import HybridRetriever


def run_retrieval_benchmark(
    repo_path: Optional[Path] = None,
    k: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute comparative benchmark across Keyword, Dense Vector, and Hybrid retrieval.
    
    Args:
        repo_path: Path to target benchmark repo (defaults to tests/fixtures/benchmark_repo).
        k: Cutoff rank for Hit@K and MRR (default: 5).
        verbose: If True, prints formatted evaluation tables.
        
    Returns:
        Dict with comparative evaluation metrics and per-query details.
    """
    if repo_path is None:
        repo_path = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "benchmark_repo"

    if not repo_path.is_dir():
        raise FileNotFoundError(f"Benchmark repository not found at: {repo_path}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "benchmark_index.db"
        with MetadataDB(db_path=db_path) as db:
            mgr = IndexManager(db=db, auto_embed=True)
            pipeline = IngestionPipeline(repo_root=repo_path, index_manager=mgr)
            
            # 1. Ingest benchmark repository
            t0 = time.perf_counter()
            report = pipeline.run()
            indexing_duration = round(time.perf_counter() - t0, 3)

            retriever = HybridRetriever(db=db)

            systems = ["keyword", "vector", "hybrid"]
            results_by_system: Dict[str, List[Dict[str, Any]]] = {s: [] for s in systems}
            latencies_by_system: Dict[str, List[float]] = {s: [] for s in systems}

            # 2. Execute benchmark queries
            for query_item in BENCHMARK_QUERIES:
                # Keyword search
                t_kw = time.perf_counter()
                kw_res = retriever.search_keyword(query_item.query, top_k=k)
                latencies_by_system["keyword"].append((time.perf_counter() - t_kw) * 1000)
                results_by_system["keyword"].append(
                    evaluate_query_results(kw_res, query_item, k=k)
                )

                # Vector search
                t_vec = time.perf_counter()
                vec_res = retriever.search_vector(query_item.query, top_k=k)
                latencies_by_system["vector"].append((time.perf_counter() - t_vec) * 1000)
                results_by_system["vector"].append(
                    evaluate_query_results(vec_res, query_item, k=k)
                )

                # Hybrid search
                t_hyb = time.perf_counter()
                hyb_res = retriever.search(query_item.query, top_k=k)
                latencies_by_system["hybrid"].append((time.perf_counter() - t_hyb) * 1000)
                results_by_system["hybrid"].append(
                    evaluate_query_results(hyb_res, query_item, k=k)
                )

            # 3. Compute aggregate scores
            metrics_summary = {}
            for s in systems:
                agg = compute_aggregate_metrics(results_by_system[s])
                avg_lat = sum(latencies_by_system[s]) / len(latencies_by_system[s])
                metrics_summary[s] = {
                    "hit_at_1": agg["hit_at_1"],
                    "hit_at_3": agg["hit_at_3"],
                    "hit_at_5": agg["hit_at_k"],
                    "hit_at_k": agg["hit_at_k"],
                    "mrr": agg["mrr"],
                    "avg_latency_ms": round(avg_lat, 2),
                    "total_positive_queries": agg["total_queries"],
                }

            if verbose:
                print("=" * 80)
                print(f"        COMPARATIVE RETRIEVAL BENCHMARK RESULTS (Top-{k} Cutoff)")
                print("=" * 80)
                print(f"Indexed Repo:         {repo_path}")
                print(f"Files Indexed:        {report.files_indexed} files ({report.total_chunks} chunks)")
                print(f"Indexing Duration:    {indexing_duration}s")
                print(f"Total Queries:        {len(BENCHMARK_QUERIES)} (12 positive, 3 negative)")
                print("-" * 80)
                print(f"{'Retrieval Method':<18} {'Hit@1':<10} {'Hit@3':<10} {'Hit@5':<10} {'MRR':<10} {'Avg Latency (ms)':<16}")
                print("-" * 80)
                for s in systems:
                    m = metrics_summary[s]
                    print(
                        f"{s.capitalize():<18} "
                        f"{m['hit_at_1']:<10.4f} "
                        f"{m['hit_at_3']:<10.4f} "
                        f"{m['hit_at_5']:<10.4f} "
                        f"{m['mrr']:<10.4f} "
                        f"{m['avg_latency_ms']:<16.2f}"
                    )
                print("=" * 80)

                print("\nCategory Breakdown (Positive Queries):")
                print(f"{'Query ID':<10} {'Category':<20} {'Keyword Hit@5':<16} {'Vector Hit@5':<16} {'Hybrid Hit@5':<16}")
                print("-" * 80)
                for i, q in enumerate(BENCHMARK_QUERIES):
                    if q.is_negative:
                        continue
                    kw_hit = results_by_system["keyword"][i]["hit_at_k"]
                    vec_hit = results_by_system["vector"][i]["hit_at_k"]
                    hyb_hit = results_by_system["hybrid"][i]["hit_at_k"]
                    print(f"{q.query_id:<10} {q.category:<20} {kw_hit:<16.0f} {vec_hit:<16.0f} {hyb_hit:<16.0f}")

            return {
                "summary": metrics_summary,
                "indexing_duration_s": indexing_duration,
                "total_chunks": report.total_chunks,
                "results_by_system": results_by_system,
            }


if __name__ == "__main__":
    run_retrieval_benchmark()
