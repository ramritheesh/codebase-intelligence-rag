# Codebase Intelligence RAG

A local-first codebase search and question-answering system that parses repositories with Python ASTs, executes hybrid retrieval (SQLite FTS5 BM25 + offline dense vectors fused via Reciprocal Rank Fusion), gates unsupported queries with deterministic abstention, and verifies line-level citations on local Ollama inference.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![SQLite FTS5](https://img.shields.io/badge/SQLite-FTS5%20%2B%20Vectors-003B57?logo=sqlite&logoColor=white)
![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FF9D00)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A0.5b-111111)
![Tests](https://img.shields.io/badge/Tests-67%20Passed-10B981)

---

## Problem Statement

Searching unfamiliar repositories with plain text grep misses conceptual relationships, while naive LLM code assistants frequently hallucinate file paths, line ranges, or nonexistent integrations (e.g., claiming a repo uses Redis or Kubernetes when it does not). This project addresses both issues by combining syntax-aware indexing, hybrid retrieval, pre-generation deterministic abstention, and post-generation claim-level citation verification—running locally without external LLM APIs.

---

## Key Features

- **Syntax-Aware Ingestion & Secret Redaction:** Parses `.py` files via Python's stdlib `ast` module (`src/ingestion/parsers/python_ast.py`) to extract module docstrings, classes, methods, and functions with exact line numbers; falls back to overlapping 50-line windows (`overlap_lines=10`) on syntax errors or non-Python files (`src/ingestion/parsers/fallback.py`). Excludes `.gitignore` patterns, binaries, and secret filenames, and redacts matched secret tokens (`src/ingestion/secret_detector.py`).
- **Hybrid Retrieval (BM25 + Dense Vectors + RRF):**
  - **Keyword:** SQLite FTS5 virtual table (`porter unicode61` tokenizer) with query sanitization for dotted/underscored identifiers (`src/retrieval/keyword.py`).
  - **Dense Vector:** Offline `SentenceTransformer` (`all-MiniLM-L6-v2`, 384-dim, L2-normalized cosine similarity) stored as BLOBs in SQLite (`src/retrieval/embedder.py`, `src/retrieval/vector.py`).
  - **Fusion:** Reciprocal Rank Fusion (`k=60`) deduplicating chunks while preserving component rank provenance (`src/retrieval/fusion.py`).
- **Deterministic Pre-LLM Abstention (`src/generation/abstention_detector.py`):** Evaluates query entities, indexed symbols, and retrieval confidence before calling the LLM to catch unsupported external technologies (e.g., Redis, Stripe, Kafka, Kubernetes), empty retrieval, partial evidence, and contradictory constants while preserving natural-language paraphrases via stem mapping.
- **Prompt Anti-Injection & Claim-Level Citation Verification:** Wraps retrieved snippets as untrusted `<code_context>` blocks (`src/generation/prompt_builder.py`), redacts secret patterns in model output, and validates `[file:start-end]` citations against retrieved chunk boundaries and sentence-level claim support (`src/generation/citation_verifier.py`). Explicitly keeps `factually_verified=False` for automated LLM output to require human review.
- **FastAPI Backend, Embedded SPA & CLI:** Provides REST endpoints (`/health`, `/status`, `/index`, `/search`, `/ask`, also mounted under `/api`), a zero-build vanilla HTML/CSS/JS UI served from `src/api/static/`, and a full CLI (`cli.py`).

---

## Architecture Overview

```mermaid
flowchart TD
    Repo["Local Repository"] --> Scanner["Scanner (.gitignore, binary & secret filter)"]
    Scanner --> Parsers["PythonASTParser / FallbackChunker (50L, 10L overlap)"]
    Parsers --> DB[("SQLite DB: chunks, FTS5, 384-d BLOBs")]

    Query["User Query"] --> Hybrid["HybridRetriever (RRF k=60)"]
    DB -->|FTS5 BM25| Hybrid
    DB -->|all-MiniLM-L6-v2 Cosine| Hybrid

    Hybrid --> Abstain{"AbstentionDetector"}
    Abstain -->|Unsupported / Insufficient| Stop["Return ABSTAINED"]
    Abstain -->|Supported| Prompt["PromptBuilder (Untrusted XML tags)"]
    Prompt --> Ollama["OllamaClient (qwen2.5:0.5b @ 127.0.0.1:11434)"]
    Ollama --> Verify["Secret Redaction + CitationVerifier"]
    Verify --> Response["GroundedAnswer + Verified Citations"]
```

---

## Screenshots

The embedded Single-Page Application is served directly by FastAPI at `http://127.0.0.1:8000`.

### 1. Main Dashboard & System Status
![Main Dashboard & System Status](docs/screenshots/01_dashboard_and_system_status.png)

### 2. Repository Ingestion & Syntax Indexing
![Repository Ingestion & Indexing](docs/screenshots/02_repository_indexing.png)

### 3. Hybrid Code Search (BM25 + Dense Vectors + RRF)
![Hybrid Code Search](docs/screenshots/03_hybrid_code_search.png)

### 4. Grounded Q&A with Verified Citations
![Grounded Q&A with Verified Citations](docs/screenshots/04_grounded_rag_answer.png)

### 5. Citation Details & Retrieved Evidence Drawer
![Citation Details & Retrieved Evidence](docs/screenshots/05_citation_details_and_evidence.png)

### 6. Deterministic Abstention Gating
![Deterministic Abstention Handling](docs/screenshots/06_abstention_handling.png)

### 7. Security & Path Traversal Prevention
![Security & Path Traversal Prevention](docs/screenshots/07_security_error_handling.png)

---

## Technology Stack

| Layer | Technology | Role |
|---|---|---|
| Language | Python 3.10+ (tested on 3.13.4; CI on 3.11) | Core runtime, stdlib `ast`, `sqlite3`, `unittest` |
| API & Schemas | FastAPI, Uvicorn, Pydantic v2 | REST endpoints, lifespan-free app factory, validation |
| Retrieval | SQLite FTS5, `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy | Lexical BM25, dense cosine search, RRF fusion |
| LLM Inference | `httpx`, local Ollama (`qwen2.5:0.5b`) | Local completion client (`temperature=0.0`, `seed=42`) |
| Frontend | HTML5, CSS3, Vanilla JavaScript | Embedded SPA served from `src/api/static/` |
| CI | GitHub Actions (`.github/workflows/ci.yml`) | `pip check`, HF cache warm-up, 67 `unittest` tests, CLI check |

---

## Project Structure

```text
codebase-intelligence-rag/
├── .github/workflows/ci.yml   # Python 3.11 CI pipeline
├── cli.py                     # CLI: index, status, chunks, query, ask, benchmark
├── evaluation/                # Retrieval, answer, and performance benchmarks
├── src/
│   ├── api/                   # FastAPI app, routes, Pydantic schemas, embedded SPA
│   ├── generation/            # AbstentionDetector, PromptBuilder, OllamaClient, CitationVerifier
│   ├── indexing/              # SQLite + FTS5 MetadataDB and IndexManager
│   ├── ingestion/             # Scanner, secret detector, Python AST & fallback parsers
│   └── retrieval/             # LocalEmbedder, KeywordRetriever, VectorRetriever, RRF, HybridRetriever
├── tests/                     # 67 unit, integration, API, and benchmark tests + fixture repo
├── pyproject.toml             # Runtime dependencies + optional extras (dev, advanced-parsers, retrieval-extras)
├── requirements.txt           # Runtime dependencies
└── requirements-dev.txt       # Development dependencies (pytest)
```

---

## Prerequisites & Installation

- Python `3.10+`
- [Ollama](https://ollama.com/) installed locally with `qwen2.5:0.5b` pulled (required only for `/ask` and CLI `ask` LLM generation; search and indexing run without Ollama)

Run all commands from the repository root (`codebase-intelligence-rag/`):

```bash
git clone https://github.com/ramritheesh/codebase-intelligence-rag.git
cd codebase-intelligence-rag

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional development test runner (`pytest`):

```bash
pip install -r requirements-dev.txt
```

> **Offline Embedding Cache Note:** `LocalEmbedder` (`src/retrieval/embedder.py`) loads `all-MiniLM-L6-v2` with `local_files_only=True` so runtime execution makes zero external network calls. On a fresh machine, pre-cache the model once before running offline:
> ```bash
> python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
> ```

---

## Running the Application

### Web Application & API
1. Start Ollama (if using `/ask`):
   ```bash
   ollama serve
   ```
2. Launch the FastAPI server from the repository root:
   ```bash
   python3 -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
   ```
3. Open `http://127.0.0.1:8000` (SPA) or `http://127.0.0.1:8000/docs` (Swagger UI).

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check Ollama, SQLite FTS5, and embedder readiness |
| `GET` | `/status` | Return indexed file/chunk counts and language breakdown |
| `POST` | `/index` | Index a local directory (rejects root `/` and sensitive OS prefixes via `BLOCKED_PATH_PREFIXES`) |
| `POST` | `/search` | Query indexed chunks (`mode`: `keyword`, `vector`, or `hybrid`) |
| `POST` | `/ask` | Run retrieval, abstention gating, Ollama generation, and citation verification |

*Example search request:*
```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "TokenValidator", "mode": "hybrid", "top_k": 5}'
```

### CLI Usage

```bash
# Index a local repository
python3 cli.py index /path/to/repository --db-path /path/to/index.db

# Check index status
python3 cli.py status --db-path /path/to/index.db

# Search chunks (keyword | vector | hybrid)
python3 cli.py query "Where is password hashing implemented" --db-path /path/to/index.db --method hybrid --top-k 5

# Ask a grounded question (requires running Ollama)
python3 cli.py ask "How are user passwords securely hashed and salted?" --db-path /path/to/index.db --model qwen2.5:0.5b --top-k 3
```

---

## Testing & Evaluation

### Automated Test Suite
Verified in a clean virtual environment installed from `requirements.txt`:

```bash
python3 -m unittest discover -s tests -v
```
- **Observed Result:** **67 tests ran, 67 passed (`OK`)** covering AST/fallback parsing, secret detection, FTS5 keyword search, dense vector retrieval, RRF fusion, abstention logic, citation verification, FastAPI routes, and pipeline integration.
- Note: API tests mock Ollama via `MockOllamaClientForAPI`; live Ollama generation is not exercised in automated CI. GitHub Actions CI (`Python CI (Tests & Dependency Check)`) passes on `main`.

### Evaluation Benchmarks
Run from the repository root against the synthetic 6-file fixture repository (`tests/fixtures/benchmark_repo`, 34 chunks, 15 queries):

```bash
python3 cli.py benchmark --type retrieval
python3 cli.py benchmark --type performance
python3 cli.py benchmark --type answer
```

**Observed Comparative Retrieval Benchmark (`cli.py benchmark --type retrieval`, Top-5 cutoff, 12 positive + 3 negative queries; latencies reflect single-run local CPU timings):**

| Retrieval Method | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Keyword (FTS5 BM25) | 0.8333 | 1.0000 | 1.0000 | 0.9167 | 0.59 |
| Dense Vector (`all-MiniLM-L6-v2`) | 0.7500 | 0.9167 | 1.0000 | 0.8403 | 6.28 |
| Hybrid (RRF, `k=60`) | 0.8333 | 1.0000 | 1.0000 | 0.9028 | 6.57 |

---

## Limitations & Known Issues

- **Working Directory Requirement:** `src/api/app.py` invokes `create_app()` at module import time using relative `"data/metadata.db"`, so importing or launching the app requires a writable current working directory (repository root).
- **Syntax Support Scope:** Only Python files receive AST-level symbol extraction; other languages use the line-window `FallbackChunker`.
- **Small Local Model Constraints:** Configured for local `qwen2.5:0.5b` inference (`temperature=0.0`), which trades synthesis richness for low local resource usage; `factually_verified` is always set to `False` so engineers review cited snippets directly.
- **Optional Extras:** `pyproject.toml` reserves `advanced-parsers` (`tree-sitter`) and `retrieval-extras` (`rank-bm25`, `chromadb`) for planned future extensions; they are not imported in the current runtime.
- **License:** No `LICENSE` file is currently present in the repository.

---

## Author

**Ram Ritheesh**
- GitHub: [github.com/ramritheesh](https://github.com/ramritheesh)
- LinkedIn: [linkedin.com/in/k-v-ram-ritheesh-068122300](https://www.linkedin.com/in/k-v-ram-ritheesh-068122300/)
