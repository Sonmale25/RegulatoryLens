# RegulatoryLens

> **Status: In Progress (M1.1 Foundation Complete)**  
> An evidence-first Retrieval-Augmented Generation (RAG) research assistant focused exclusively on official **Reserve Bank of India (RBI)** regulatory documents.  
> *Disclaimer: Portfolio / research engineering project — not a production banking compliance platform and not legal or regulatory advice.*

---

## Overview

RegulatoryLens is designed to help analysts, researchers, and engineers query dense official RBI publications (Master Directions, Master Circulars, Notifications, and FAQs) using natural language while preserving strict document-level and **1-indexed page-level provenance**.

Core regulatory lookup challenges it targets:
- **High lookup friction** across long PDFs containing exact circular identifiers, thresholds, and exceptions.
- **Unreliable paraphrases** from general-purpose LLMs that blend outdated and active rules or omit source pages.
- **Silent failure under missing evidence**, where assistants answer confidently instead of abstaining.

---

## Current Implementation Status

### Implemented (M0 & M1.1 — Verified Offline)
- **Engineering foundation (M0):** Modular Python 3.11 package (`src/regulatory_lens/`), Pydantic Settings configuration (`config.py`), secret-redacting logging (`logging_config.py`), and domain exceptions (`exceptions.py`).
- **Canonical Pydantic v2 data contracts:** `DocumentMetadata`, `PageRecord`, `ChunkRecord`, `RetrievalHit`, `EvidenceBundle`, `Citation`, `AnswerResponse`, `BenchmarkItem`, `RetrievalMetrics`, `AbstentionMetrics`, and `EvalRunReport` (`src/regulatory_lens/models.py`).
- **JSON corpus manifest validation:** Strict UTF-8 JSON array loader enforcing `DocumentMetadata` validation, 1-indexed error context, and duplicate `doc_id` detection (`src/regulatory_lens/ingestion/manifest.py`).
- **Local PDF SHA-256 verification:** Incremental chunked hashing and path-traversal/symlink-safe file verification against manifest checksums (`src/regulatory_lens/ingestion/checksum.py`).
- **Offline test suite & linting:** 51 passing tests (plus 1 OS-conditional symlink test skipped when Windows privileges disallow symlink creation), passing `ruff check` and `ruff format --check`.

### Planned (Not Yet Implemented)
- Page-by-page PDF text extraction (`pymupdf`) with low-text/scanned-page detection and page-scoped chunking.
- Dense indexing (Sentence Transformers + FAISS `IndexFlatIP`) and sparse lexical indexing (BM25 persisted as tokenized JSONL, no `pickle`).
- Hybrid retrieval via Reciprocal Rank Fusion (RRF) and optional cross-encoder reranking.
- Evidence sufficiency gate and explicit abstention when supporting evidence is unavailable.
- Provider-agnostic `LLMProvider` abstraction (local Ollama or cloud LLM API + `MockLLMProvider` for offline tests).
- Prompt-injection boundary escaping (`<untrusted_evidence>`), deterministic `[C1]`..`[Ck]` citation mapping, and version/effective-date status display.
- Single-page Streamlit UI for interactive querying and evidence inspection.
- Reproducible offline evaluation harness (`HitRate@K`, `Recall@K`, `Precision@K`, `MRR`, latency, abstention confusion matrix, and manual faithfulness review).

*(No screenshots, benchmarks, performance metrics, or live demo exist yet.)*

---

## Architecture Overview

```text
Official RBI PDFs (data/raw/) + data/corpus_manifest.json
        │
        ▼
  Ingestion      manifest.py [done] → checksum.py [done] → pdf_loader.py [planned] → chunker.py [planned]
        │
        ▼
  Indexing       SentenceTransformers + FAISS IndexFlatIP + BM25 JSONL + index_manifest.json [planned]
        │
        ▼
  Retrieval      Dense / BM25 / RRF + optional CrossEncoder Reranker + Sufficiency Gate [planned]
        │
        ▼
  Generation     Escaped <untrusted_evidence> prompts + LLMProvider + CitationValidator [planned]
        │
        ▼
  Interfaces     Streamlit UI (localhost) & Offline Evaluation CLI [planned]
```

Full component diagrams, Pydantic contracts, import boundaries, and security controls are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Technology Stack

**Currently installed (`pyproject.toml`):**
- Python 3.11
- `pydantic` v2 & `pydantic-settings`
- `pytest` & `ruff`

**Planned for upcoming milestones:**
- `pymupdf` (page-preserving PDF extraction)
- `sentence-transformers`, `faiss-cpu`, `rank-bm25`, `numpy` (hybrid retrieval & optional reranking)
- `httpx` (thin LLM provider calls)
- `streamlit` (local interactive UI)

---

## Setup & Running Tests

> Note: Keep virtual environments and caches isolated locally. Only M0/M1.1 offline dependencies are currently installed.

```powershell
# Create & activate a Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install package with dev dependencies
pip install -e ".[dev]"

# Run offline tests and lint checks
pytest -v
ruff check .
ruff format --check .
```

---

## Development Roadmap

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **M0** | Environment setup, package scaffold, config, logging, exceptions | Complete |
| **M1.1** | Canonical Pydantic v2 models, JSON manifest loader, SHA-256 verification | Complete |
| **M1.2** | PyMuPDF page-preserving extraction & page-scoped chunker | Next |
| **M2** | Embeddings, FAISS `IndexFlatIP`, BM25 JSONL, RRF hybrid retrieval | Planned |
| **M3** | Sufficiency gate, `LLMProvider` abstraction, prompt hardening, citations | Planned |
| **M4** | Streamlit interactive UI (`localhost`) | Planned |
| **M5** | Optional cross-encoder reranking with graceful fallback | Planned |
| **M6** | Offline evaluation harness & manually verified RBI benchmark | Planned |
| **M7** | Hardening, documentation sync & final reproducibility audit | Planned |

---

## Canonical Documentation

- [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md) — Scope, requirements, and non-goals
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, diagrams, data contracts, and security
- [docs/DECISIONS.md](docs/DECISIONS.md) — Architectural Decision Records
- [docs/DATA_AND_EVALUATION.md](docs/DATA_AND_EVALUATION.md) — Official RBI source verification and versioning policy
- [docs/EVALUATION_SPEC.md](docs/EVALUATION_SPEC.md) — Reproducible benchmark schema and metrics
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Milestones, acceptance criteria, and test plan
- [docs/CORPUS_CANDIDATES.md](docs/CORPUS_CANDIDATES.md) — Official RBI candidate shortlist (pending manual PDF download)
- [AGENTS.md](AGENTS.md) — Engineering and safety rules for coding agents
