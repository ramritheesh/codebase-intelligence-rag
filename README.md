# Codebase Intelligence RAG

A local-first system that indexes software repositories, understands code structure via Abstract Syntax Trees (AST), performs hybrid retrieval (BM25 + Dense Vectors + RRF), and answers engineering questions using local Ollama inference with deterministic abstention and line-level citation verification.

Designed for Apple Silicon (MacBook Air M2) with zero cloud dependencies, local Ollama LLM inference (`qwen2.5:0.5b`), lightweight metadata storage via SQLite FTS5, and an embedded modern Single-Page Application (SPA) served by FastAPI.

---

## Interactive Web Application Screenshots

The application includes an embedded Single-Page Application (SPA) served directly by the FastAPI backend at `http://127.0.0.1:8000`.

### 1. Main Dashboard & System Status
Displays live connectivity indicators for the local Ollama daemon (`qwen2.5:0.5b`), SQLite FTS5 database, and `all-MiniLM-L6-v2` embedding engine with Metal Performance Shaders (`mps`) acceleration.

![Main Dashboard & System Status](docs/screenshots/01_dashboard_and_system_status.png)

### 2. Repository Ingestion & Syntax Indexing
Scans local repositories, extracts functions, classes, and methods using Python AST parsing, generates dense vector embeddings, and provides real-time chunking and language telemetry.

![Repository Ingestion & Indexing](docs/screenshots/02_repository_indexing.png)

### 3. Hybrid Code Search (BM25 + Dense Vectors + RRF)
Combines SQLite FTS5 keyword matching and MiniLM semantic search via Reciprocal Rank Fusion ($k=60$). Results display syntax-aware chunk boundaries, relevance scores, and copyable code blocks.

![Hybrid Code Search](docs/screenshots/03_hybrid_code_search.png)

### 4. Grounded Q&A with Verified Citations
Answers codebase questions strictly grounded in retrieved evidence using local Ollama (`qwen2.5:0.5b`). Features line-level verified citations, claim support validation, and a prominent factual accuracy disclaimer.

![Grounded Q&A with Verified Citations](docs/screenshots/04_grounded_rag_answer.png)

### 5. Citation Details & Retrieved Evidence Drawer
Allows engineers to expand and inspect the exact candidate code chunks and similarity scores passed into the model prompt for complete transparency and auditability.

![Citation Details & Retrieved Evidence](docs/screenshots/05_citation_details_and_evidence.png)

### 6. Deterministic Abstention Gating
Prevents hallucinations by detecting questions asking about external technologies or unsupported symbols (e.g., Kubernetes, Helm, Redis) before invoking the LLM, returning a clear abstention explanation in sub-second latency.

![Deterministic Abstention Handling](docs/screenshots/06_abstention_handling.png)

### 7. Security & Path Traversal Prevention
Enforces security validation on repository paths, preventing directory traversal attacks and rejecting sensitive system locations (`/etc`, `/System`, root `/`).

![Security & Path Traversal Prevention](docs/screenshots/07_security_error_handling.png)

---

## Architecture Highlights

1. **Deterministic Relevance & Abstention Engine:**
   - Evaluates query entities, indexed symbols, and retrieval confidence to detect unsupported questions before invoking the LLM.
   - Preserves natural-language paraphrases through morphological stemming while catching external unindexed technologies (e.g., Redis, Stripe, Kafka).
   - Detects partial evidence, unanswerable queries, and contradictory code assertions.
   - Achieves 100% abstention recall with zero missed abstentions on unsupported queries.

2. **Claim-Level Citation Verification:**
   - Validates that every citation refers to an authentic indexed chunk within legitimate line boundaries.
   - Verifies claim-level support: checks that the claim sentence citing a code chunk actually discusses entities and operations substantiated by that chunk.
   - Rejects malformed ranges (negative/inverted lines), fabricated files, and out-of-bounds line numbers.
   - Safely clamps partially overlapping citation windows to substantiated chunk lines.
   - Explicitly decouples `citations_verified` (structural/lexical confirmation) from `factually_verified` (always False for automated LLM output; requires human review).

3. **Hybrid Retrieval Layer:**
   - **Keyword (BM25):** SQLite FTS5 embedded search with porter stemmer.
   - **Dense Vector:** Offline SentenceTransformer (`all-MiniLM-L6-v2`) with L2-normalized cosine similarity.
   - **Hybrid Fusion:** Reciprocal Rank Fusion ($k=60$) deduplicating candidates while preserving component rank provenance.

4. **FastAPI Backend & Embedded SPA:**
   - Modular REST API endpoints (`/health`, `/status`, `/index`, `/search`, `/ask`) with validated Pydantic schemas.
   - Zero-dependency client-side architecture (pure HTML5, CSS3, vanilla JS) with no `npm` or node build tool overhead.
   - Fully local execution: bound to loopback `127.0.0.1` by default.

---

## Installation & Setup

### 1. Create and Activate a Virtual Environment
```bash
git clone https://github.com/ramritheesh/codebase-intelligence-rag.git
cd codebase-intelligence-rag
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional development test runner (`pytest`):
```bash
pip install -r requirements-dev.txt
```

> **Offline Embedding Cache Note:** `LocalEmbedder` (`src/retrieval/embedder.py`) loads `all-MiniLM-L6-v2` with `local_files_only=True` to guarantee zero external network calls during runtime. On a brand-new machine, pre-cache `sentence-transformers/all-MiniLM-L6-v2` in your local Hugging Face cache once before running offline or executing vector retrieval tests.

---

## Quickstart: Web Application

Run all commands from the repository root (`codebase-intelligence-rag/`).

### 1. Start Local Ollama
Ensure Ollama is running with the local `qwen2.5:0.5b` model:
```bash
ollama serve
```

### 2. Launch FastAPI Server
```bash
python3 -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your web browser. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

---

## CLI Usage

### 1. Index a repository
```bash
python3 cli.py index /path/to/repository --db-path /path/to/index.db
```

### 2. Inspect repository and vector status
```bash
python3 cli.py status --db-path /path/to/index.db
```

### 3. Search code chunks
```bash
python3 cli.py query "Where is password hashing implemented" --db-path /path/to/index.db --method hybrid --top-k 5
```

### 4. Ask questions with local Ollama
```bash
python3 cli.py ask "How are user passwords securely hashed and salted?" --db-path /path/to/index.db --model qwen2.5:0.5b --top-k 3
```

### 5. Run Evaluation Benchmarks
- **Comparative Retrieval Benchmark:**
  ```bash
  python3 cli.py benchmark --type retrieval
  ```
- **Practical Performance & Storage Benchmark:**
  ```bash
  python3 cli.py benchmark --type performance
  ```
- **Grounded Answer Quality Benchmark:**
  ```bash
  python3 cli.py benchmark --type answer
  ```

---

## Automated Test Suite

Run all 67 unit, integration, benchmark, and API tests:
```bash
python3 -m unittest discover -s tests -v
```
