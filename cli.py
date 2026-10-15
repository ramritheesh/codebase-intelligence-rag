"""Command-line interface for Codebase Intelligence RAG ingestion, indexing, retrieval, and evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.generation.answer_engine import AnswerEngine
from src.generation.ollama_client import OllamaClient
from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid import HybridRetriever


def cmd_index(args: argparse.Namespace) -> None:
    """Index a repository."""
    repo_path = Path(args.repo_path).resolve()
    if not repo_path.is_dir():
        print(f"Error: Target path does not exist or is not a directory: {repo_path}", file=sys.stderr)
        sys.exit(1)

    db_path = Path(args.db_path).resolve() if args.db_path else repo_path / ".codebase_index.db"
    print(f"[*] Initializing index database at: {db_path}")
    db = MetadataDB(db_path=db_path)
    index_mgr = IndexManager(db=db, auto_embed=not args.no_embeddings)

    print(f"[*] Ingesting repository: {repo_path} (auto-embed: {not args.no_embeddings})")
    pipeline = IngestionPipeline(
        repo_root=repo_path,
        index_manager=index_mgr,
        max_file_size_bytes=args.max_file_size_bytes,
    )

    report = pipeline.run()

    print("\n" + "=" * 50)
    print("           INGESTION REPORT")
    print("=" * 50)
    print(f"Repository:        {report.repository_path}")
    print(f"Scanned files:     {report.total_files_scanned}")
    print(f"Indexed (new/mod): {report.files_indexed}")
    print(f"Unchanged (skip):  {report.files_unchanged}")
    print(f"Ignored (.git/env):{report.files_ignored}")
    print(f"Secret files:      {report.files_secret}")
    print(f"Oversized files:   {report.files_oversized}")
    print(f"Deleted files:     {report.files_deleted}")
    print(f"Total chunks:      {report.total_chunks}")
    print(f"Duration:          {report.duration_seconds}s")
    print("=" * 50)

    if report.errors:
        print("\nErrors encountered:")
        for err in report.errors:
            print(f"  - {err['file_path']}: {err['error']}")


def cmd_status(args: argparse.Namespace) -> None:
    """Show status of indexed repository."""
    db_path = Path(args.db_path).resolve()
    if not db_path.is_file():
        print(f"No index database found at: {db_path}")
        sys.exit(1)

    db = MetadataDB(db_path=db_path)
    files = db.get_all_files()
    chunk_count = db.get_chunk_count()
    chunk_ids, matrix = db.get_all_embeddings()

    print(f"Database:        {db_path}")
    print(f"Total files:     {len(files)}")
    print(f"Total chunks:    {chunk_count}")
    print(f"Stored vectors:  {len(chunk_ids)} (dim: {matrix.shape[1] if matrix.size else 0})\n")
    print(f"{'File Path':<45} {'Language':<12} {'Size (bytes)':<14} {'Chunks':<8}")
    print("-" * 83)
    for f in files[: args.limit]:
        print(f"{f.file_path:<45} {f.language:<12} {f.file_size_bytes:<14} {f.chunk_count:<8}")
    if len(files) > args.limit:
        print(f"... and {len(files) - args.limit} more files (use --limit to show more)")


def cmd_chunks(args: argparse.Namespace) -> None:
    """View chunks for a specific file."""
    db_path = Path(args.db_path).resolve()
    if not db_path.is_file():
        print(f"No index database found at: {db_path}")
        sys.exit(1)

    db = MetadataDB(db_path=db_path)
    chunks = db.get_chunks_for_file(args.file_path)
    if not chunks:
        print(f"No chunks found for file: {args.file_path}")
        return

    print(f"Found {len(chunks)} chunks for {args.file_path}:\n")
    for idx, c in enumerate(chunks, 1):
        sym = f"[{c.symbol_type}] {c.symbol_name}" if c.symbol_name else "[block]"
        print(f"--- Chunk #{idx} (Lines {c.start_line}-{c.end_line}) {sym} ---")
        print(f"ID: {c.chunk_id}")
        preview = c.content[:200] + ("..." if len(c.content) > 200 else "")
        print(f"Content preview:\n{preview}\n")


def cmd_query(args: argparse.Namespace) -> None:
    """Query the codebase index using keyword, vector, or hybrid retrieval."""
    db_path = Path(args.db_path).resolve()
    if not db_path.is_file():
        print(f"Error: Database file does not exist: {db_path}", file=sys.stderr)
        sys.exit(1)

    db = MetadataDB(db_path=db_path)
    retriever = HybridRetriever(db=db)

    print(f"[*] Query: '{args.query}' (Method: {args.method}, Top-K: {args.top_k})")

    if args.method == "keyword":
        results = retriever.search_keyword(args.query, top_k=args.top_k)
    elif args.method == "vector":
        results = retriever.search_vector(args.query, top_k=args.top_k)
    else:
        results = retriever.search(args.query, top_k=args.top_k)

    if not results:
        print("[-] No matching code chunks found.")
        return

    print(f"\n[+] Found {len(results)} matching chunks:\n")
    for r in results:
        sym_info = f" -> {r.symbol_name} ({r.symbol_type})" if r.symbol_name else ""
        print(f"Rank #{r.rank} [Score: {r.score:.4f}] {r.file_path}:{r.start_line}-{r.end_line}{sym_info}")
        if "rrf_ranks" in r.metadata:
            ranks = r.metadata["rrf_ranks"]
            print(f"   RRF component ranks: keyword={ranks.get('keyword', '-')}, vector={ranks.get('vector', '-')}")
        snippet_lines = r.content.splitlines()[:5]
        snippet = "\n   | ".join(snippet_lines)
        print(f"   | {snippet}")
        if len(r.content.splitlines()) > 5:
            print(f"   | ... ({len(r.content.splitlines()) - 5} more lines)")
        print()


def cmd_ask(args: argparse.Namespace) -> None:
    """Ask a question about the indexed codebase using local Ollama and verified citations."""
    db_path = Path(args.db_path).resolve()
    if not db_path.is_file():
        print(f"Error: Database file does not exist: {db_path}", file=sys.stderr)
        sys.exit(1)

    db = MetadataDB(db_path=db_path)
    retriever = HybridRetriever(db=db)
    client = OllamaClient(model=args.model)
    engine = AnswerEngine(retriever=retriever, ollama_client=client)

    print(f"[*] Asking: '{args.question}' (Model: {args.model}, Top-K: {args.top_k})")
    ans = engine.answer_question(args.question, top_k=args.top_k)

    print("\n" + "=" * 70)
    print(f"STATUS: {ans.status.value.upper()} (Latency: {ans.latency_seconds:.2f}s)")
    if ans.abstention_reason:
        print(f"Abstention Reason: {ans.abstention_reason}")
    print("=" * 70)
    print("\nANSWER:\n")
    print(ans.answer)
    print("\n" + "-" * 70)
    print(f"VERIFIED CITATIONS ({len(ans.citations)} valid, {ans.unverified_citations_removed} rejected):")
    if ans.rejection_breakdown:
        breakdown_str = ", ".join(f"{k}: {v}" for k, v in ans.rejection_breakdown.items() if v > 0)
        if breakdown_str:
            print(f"  (Rejection Breakdown -> {breakdown_str})")
    if ans.citations:
        for idx, cit in enumerate(ans.citations, 1):
            sym = f" -> {cit.symbol_name}" if cit.symbol_name else ""
            print(f"  [{idx}] {cit.file_path}:{cit.start_line}-{cit.end_line}{sym}")
            print(f"      Verification Note: {cit.verification_note}")
            if cit.excerpt:
                print(f"      Excerpt:\n      | " + "\n      | ".join(cit.excerpt.splitlines()[:3]))
    else:
        print("  None.")
    print("-" * 70)
    print("VERIFICATION INTEGRITY NOTE:")
    print(f"  Citations Structurally Verified: {ans.citations_verified}")
    print("  Factually Verified:              False (Automated structural verification only)")
    print("=" * 70)


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run comparative retrieval, answer quality, or performance benchmarks."""
    b_type = args.type
    repo = Path(args.repo_path).resolve() if args.repo_path else None

    if b_type in ("retrieval", "all"):
        from evaluation.run_benchmark import run_retrieval_benchmark
        run_retrieval_benchmark(repo_path=repo)

    if b_type in ("performance", "all"):
        from evaluation.performance_benchmark import run_performance_benchmark
        run_performance_benchmark(repo_path=repo)

    if b_type in ("answer", "all"):
        from evaluation.answer_benchmark import run_answer_benchmark
        run_answer_benchmark(repo_path=repo)


def main() -> None:
    parser = argparse.ArgumentParser(description="Codebase Intelligence RAG - CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # index command
    idx_parser = subparsers.add_parser("index", help="Index a repository")
    idx_parser.add_argument("repo_path", help="Path to software repository")
    idx_parser.add_argument("--db-path", help="Path to SQLite index database", default=None)
    idx_parser.add_argument("--max-file-size-bytes", type=int, default=512_000, help="Max file size (bytes)")
    idx_parser.add_argument("--no-embeddings", action="store_true", help="Skip dense vector embeddings generation")
    idx_parser.set_defaults(func=cmd_index)

    # status command
    stat_parser = subparsers.add_parser("status", help="Inspect indexed status")
    stat_parser.add_argument("--db-path", required=True, help="Path to SQLite index database")
    stat_parser.add_argument("--limit", type=int, default=25, help="Number of files to display")
    stat_parser.set_defaults(func=cmd_status)

    # chunks command
    chunk_parser = subparsers.add_parser("chunks", help="View chunks for an indexed file")
    chunk_parser.add_argument("--db-path", required=True, help="Path to SQLite index database")
    chunk_parser.add_argument("file_path", help="Relative file path")
    chunk_parser.set_defaults(func=cmd_chunks)

    # query command
    qry_parser = subparsers.add_parser("query", help="Search the indexed codebase")
    qry_parser.add_argument("query", help="Natural language query or code symbol")
    qry_parser.add_argument("--db-path", required=True, help="Path to SQLite index database")
    qry_parser.add_argument("--method", choices=["keyword", "vector", "hybrid"], default="hybrid", help="Retrieval method")
    qry_parser.add_argument("--top-k", type=int, default=5, help="Number of results to retrieve")
    qry_parser.set_defaults(func=cmd_query)

    # ask command
    ask_parser = subparsers.add_parser("ask", help="Ask a question and generate a grounded answer with local Ollama")
    ask_parser.add_argument("question", help="Question to ask about the codebase")
    ask_parser.add_argument("--db-path", required=True, help="Path to SQLite index database")
    ask_parser.add_argument("--model", default="qwen2.5:0.5b", help="Ollama model name")
    ask_parser.add_argument("--top-k", type=int, default=3, help="Number of code chunks to provide as context")
    ask_parser.set_defaults(func=cmd_ask)

    # benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run evaluation benchmarks")
    bench_parser.add_argument("--type", choices=["retrieval", "answer", "performance", "all"], default="retrieval", help="Benchmark type")
    bench_parser.add_argument("--repo-path", default=None, help="Path to repository to evaluate")
    bench_parser.set_defaults(func=cmd_benchmark)

    parsed = parser.parse_args()
    parsed.func(parsed)


if __name__ == "__main__":
    main()
