# RegulatoryLens

> **Status: Core RAG Pipeline & CLI Complete (M0, M1, M2, M3, M6.1–M6.3 Verified Offline)**
>
> An evidence-first Retrieval-Augmented Generation (RAG) research assistant focused exclusively on official **Reserve Bank of India (RBI)** regulatory documents.
>
> *Disclaimer: Portfolio and research engineering project — **not** a production banking compliance platform and **not** legal, regulatory, or compliance advice.*

---

## 1. Project Overview & Problem Statement

Official RBI publications (Master Directions, Master Circulars, Notifications, and FAQs) are long, dense PDFs containing exact circular identifiers, numerical thresholds, definitions, and amendment histories. General-purpose LLMs struggle with three failure modes on regulatory text:

1. **High lookup friction** across multi-page PDFs combining narrative guidance with exact circular/section codes.
2. **Low provenance & version awareness** when models paraphrase without exact page references or blend active and superseded rules.
3. **Silent failure under missing evidence**, where assistants answer confidently instead of abstaining.

**RegulatoryLens** addresses these challenges with a transparent, direct Python 3.11 RAG pipeline that enforces **1-indexed page-level provenance**, **hybrid dense + sparse retrieval**, **pre- and post-generation abstention**, **untrusted-evidence delimiter hardening**, and **deterministic citation mapping** — without heavy orchestration frameworks or external vector databases.

---

## 2. Core Features & Capabilities

- **Manifest & Integrity Verification (`ingestion/`):** Strict UTF-8 JSON array validation against `DocumentMetadata`, incremental chunked SHA-256 verification, and path-traversal/symlink-safe file resolution.
- **Page-Preserving Extraction & Chunking (`ingestion/`):** PyMuPDF extraction preserving exact 1-indexed PDF page numbers, low-text/scanned-page detection (`is_low_text=True`), and deterministic page-scoped overlapping chunking (`{doc_id}::p{page:04d}::c{idx:03d}`).
- **Dual Indexing (`indexing/`):** L2-normalized Sentence Transformers embeddings (`BAAI/bge-small-en-v1.5`, 384-dim) stored in exact FAISS `IndexFlatIP`, plus an identifier-preserving BM25 corpus persisted as plain JSONL (**no `pickle`**).
- **Index Snapshot Validation:** `index_manifest.json` written **last** and verified on every load against `chunks.jsonl`, `faiss.index`, `faiss.index.ids.json`, and `bm25_corpus.jsonl`.
- **Hybrid Retrieval (`retrieval/`):** `dense`, `bm25`, and `hybrid` modes fused via Reciprocal Rank Fusion (RRF, `k=60`), preserving per-retriever ranks and scores.
- **Evidence Sufficiency Gate (`retrieval/gate.py`):** Pre-LLM abstention gate evaluating mode-appropriate scores (never comparing `rrf_score` directly to dense cosine thresholds).
- **Prompt Hardening & Deterministic Citations (`generation/`):** Escaped `<untrusted_evidence>` containers, anti-injection system instructions, `INSUFFICIENT_EVIDENCE:` sentinel handling, and deterministic `[C1]`..`[Ck]` citation construction strictly from `ChunkRecord` metadata.
- **Provider-Agnostic LLM Layer (`generation/providers.py`):** Narrow `LLMProvider` `Protocol` with deterministic offline `MockLLMProvider` for tests and dry runs.
- **Offline Evaluation Harness (`evaluation/`):** Pure retrieval metrics (`HitRate@K`, `Recall@K`, `Precision@K`, `MRR`, avg/p95 latency), abstention confusion counts, citation page-overlap rate, and atomic JSON/Markdown/CSV report writers.
- **Thin Stdlib CLI (`cli.py`):** `ingest`, `query` (including `--json`), and `eval` (`--retrieval-only` or full) using `argparse`.

---

## 3. Architecture & System Workflow

```mermaid
flowchart TD
    subgraph Offline["Offline Ingestion & Indexing"]
        PDF["Official RBI PDFs (data/raw/)"]
        MAN["data/corpus_manifest.json"]
        ING["ingestion: manifest + SHA-256 + PyMuPDF + chunker"]
        IDX["indexing: Embedder + FAISS IndexFlatIP + BM25 JSONL"]
        CHUNKS["chunks.jsonl"]
        FAISS["faiss.index + faiss.index.ids.json"]
        BM25["bm25_corpus.jsonl"]
        IMETA["index_manifest.json (written last)"]
    end

    subgraph Runtime["Runtime Query Pipeline (QueryPipeline)"]
        CLI["CLI (cli.py: ingest | query | eval)"]
        RET["HybridRetriever (dense | bm25 | hybrid RRF)"]
        GATE["Evidence Sufficiency Gate (gate.py)"]
        PROMPT["Prompt Builder (escaped untrusted_evidence)"]
        LLM["LLMProvider (MockLLMProvider; live adapters planned)"]
        CIT["Citation Validator ([C1]..[Ck] -> Citation)"]
        RESP["AnswerResponse + Warnings + Timings"]
    end

    subgraph Eval["Offline Evaluation Harness"]
        BENCH["eval_benchmark.jsonl (manually verified)"]
        RUNNER["runner.py (retrieval-only | full)"]
        REP["reporter.py (JSON + Markdown + review CSV)"]
    end

    PDF --> ING
    MAN --> ING
    ING --> CHUNKS
    CHUNKS --> IDX
    IDX --> FAISS
    IDX --> BM25
    IDX --> IMETA

    CLI --> RET
    FAISS --> RET
    BM25 --> RET
    CHUNKS --> RET
    IMETA --> RET
    RET --> GATE
    GATE -->|"insufficient"| RESP
    GATE -->|"sufficient"| PROMPT
    PROMPT --> LLM
    LLM --> CIT
    CIT --> RESP

    BENCH --> RUNNER
    RET -.-> RUNNER
    RESP -.-> RUNNER
    RUNNER --> REP
```

Full component diagrams, Pydantic v2 data contracts, module import boundaries, and security controls are maintained in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 4. Technology Stack

- **Language & Validation:** Python 3.11, Pydantic v2, `pydantic-settings`
- **PDF Ingestion:** PyMuPDF (`pymupdf`)
- **Dense Retrieval:** `sentence-transformers` (lazy-loaded `BAAI/bge-small-en-v1.5`, CPU PyTorch), `faiss-cpu` (`IndexFlatIP`), `numpy`
- **Sparse Retrieval:** `rank-bm25` (`BM25Okapi`) persisted as UTF-8 JSONL
- **CLI:** Python stdlib `argparse`
- **Testing & Quality:** `pytest`, `ruff`

*Intentionally excluded:* LangChain, LangGraph, LlamaIndex, cloud vector databases, relational databases, `pickle` serialization, web scraping, and OCR pipelines.

---

## 5. Retrieval Architecture

1. **Dense Retrieval (`dense`):** Queries and chunks are L2-normalized and searched via exact FAISS `IndexFlatIP` (exact cosine similarity with deterministic tie-breaking).
2. **Sparse Lexical Retrieval (`bm25`):** `BM25Okapi` operates on tokens produced by the identifier-preserving regex `r"[a-z0-9]+(?:[./-][a-z0-9]+)*"` after lowercasing, preserving RBI circular numbers (`rbi/2023-24/53`), sections (`45-ia`), decimals (`4.5`), dates (`2025-05-08`), and acronyms (`kyc`, `nbfc`, `ppi`). Non-positive BM25 scores are filtered out.
3. **Hybrid Retrieval (`hybrid`):** Reciprocal Rank Fusion combines top-`candidate_k` dense and BM25 lists using `1 / (k + rank)` (`k=60` default), deduplicating by `chunk_id` while preserving individual dense/BM25 ranks and scores.

*(Note: `hybrid_rerank` is reserved in `RetrievalMode` for optional cross-encoder reranking in M5 and is explicitly rejected until implemented.)*

---

## 6. Evidence Sufficiency & Abstention

Abstention operates at two layers:
1. **Pre-LLM Gate (`src/regulatory_lens/retrieval/gate.py`):** Returns `sufficient=False` immediately when no hits are retrieved or when mode-appropriate score thresholds fail (default placeholder `MIN_DENSE_SCORE=0.35`; **uncalibrated until evaluated on a real RBI benchmark**). An optional BM25 exact-match override and rerank threshold are supported when configured.
2. **LLM Abstention Sentinel (`src/regulatory_lens/generation/citations.py`):** The system prompt instructs the model to emit `INSUFFICIENT_EVIDENCE: <reason>` whenever retrieved passages do not answer the question. The validator converts this into `abstained=True` with zero speculative citations.

---

## 7. Citation Validation & Evidence Security

- **Prompt-Injection Isolation:** System instructions stay strictly in `role="system"`. Every retrieved chunk is placed in `role="user"` inside `<untrusted_evidence id="C1">...</untrusted_evidence>`, with literal opening/closing tag sequences escaped before insertion (`escape_untrusted_evidence()`).
- **Deterministic Citation Mapping:** Post-generation validation extracts `[C\d+]` markers, strips unverified markers (e.g., `[C99]`) with a warning, warns if a non-abstained answer contains zero valid citations, and builds every `Citation` strictly from `ChunkRecord` metadata — never from raw LLM-generated titles, dates, or page numbers.
- **No Tool Surface / No `pickle` / Redacted Logging:** No tool execution, `eval`, shell, or web access is exposed to the LLM. BM25 artifacts use JSONL only. `logging_config.py` applies best-effort secret redaction to log messages.

---

## 8. Evaluation Framework & Metrics

Defined in [docs/EVALUATION_SPEC.md](docs/EVALUATION_SPEC.md) and implemented in `src/regulatory_lens/evaluation/`:
- **Retrieval Metrics (answerable items, page-ref level `{doc_id}::p{page:04d}` deduplicated by earliest rank):** `HitRate@K`, `Recall@K`, `Precision@K` (fixed `K` denominator), `MRR`, `avg_latency_ms`, and nearest-rank `p95_latency_ms` (measured after one warm-up call).
- **Abstention Confusion Counts (full eval):** `tp_abstained_unanswerable`, `fn_answered_unanswerable`, `tn_answered_answerable`, `fp_abstained_answerable`.
- **Citation Metrics (full eval):** `citation_page_overlap_rate` is computed over answered answerable items. `citation_validity_rate` is **currently `None` (`N/A`)** because `AnswerResponse` does not yet expose pre-strip inline `[C*]` marker totals — values are never fabricated post-strip.
- **Outputs:** Atomic `<run_id>.json`, `<run_id>.md`, and (for full eval) `<run_id>_manual_review.csv` with overwrite protection and safe `run_id` validation.

*No real-world RBI benchmark evaluation has been run yet.*

---

## 9. CLI Usage Examples

Invoke via module execution:

```powershell
# Build local index artifacts from corpus_manifest.json and data/raw/
python -m regulatory_lens.cli ingest
python -m regulatory_lens.cli ingest --manifest path\to\corpus_manifest.json --raw-dir path\to\raw --index-dir path\to\index --strict

# Query the local index (defaults to MockLLMProvider until live adapters are implemented)
python -m regulatory_lens.cli query "What are the KYC verification requirements?" --mode hybrid
python -m regulatory_lens.cli query "RBI/2023-24/53" --mode bm25 --json

# Run evaluation harness
python -m regulatory_lens.cli eval --retrieval-only
python -m regulatory_lens.cli eval --benchmark data\eval\eval_benchmark.jsonl --reports-dir reports --run-id run_001
```

*Notes:*
- `query` clearly labels mock output with `[MOCK OUTPUT]` so deterministic placeholders are never mistaken for live LLM answers.
- Requesting unimplemented live providers (`ollama`, `openai_compatible`, `gemini`) or `hybrid_rerank` exits non-zero with a concise error message rather than silently falling back.

---

## 10. Installation & Setup

### Prerequisites
- Python **3.11** (`>=3.11,<3.12`)
- Windows PowerShell 5.1 (use `;` instead of `&&` / `||`)
- Keep caches and virtual environments on a drive with sufficient free space (on the development machine, caches are redirected under `D:\RegulatoryLens\.cache\`).

### Recommended Setup (Using `uv` + CPU-Only PyTorch)

```powershell
# Redirect caches/temp files to project cache directory
New-Item -ItemType Directory -Force -Path .cache\tmp, .cache\uv, .cache\huggingface, .cache\torch | Out-Null
$env:TEMP = "$PWD\.cache\tmp"
$env:TMP = "$PWD\.cache\tmp"
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:TORCH_HOME = "$PWD\.cache\torch"

# Create Python 3.11 virtual environment
uv venv .venv --python "C:\Program Files\Python311\python.exe"

# Install CPU-only PyTorch first (keeps disk footprint compact)
uv pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu

# Install RegulatoryLens and dev dependencies in editable mode
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"
```

*(Note: If you have a supported NVIDIA GPU and sufficient disk space, you may install a CUDA PyTorch wheel instead of the CPU index.)*

---

## 11. Configuration & Environment Variables

Copy `.env.example` to `.env` for local overrides (`.env` is gitignored). All settings are validated by `Settings` in [src/regulatory_lens/config.py](src/regulatory_lens/config.py).

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DATA_DIR` / `REPORTS_DIR` / `CACHE_DIR` | `<root>/data`, `reports`, `.cache` | Base filesystem directories |
| `HF_HOME` / `TORCH_HOME` | `<cache>/huggingface`, `<cache>/torch` | Local model caches |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL`) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `180` | Page-scoped chunking parameters |
| `MIN_PAGE_CHARS` | `30` | Threshold for flagging low-text/scanned pages |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence Transformers model ID |
| `ENABLE_RERANKER` / `RERANKER_MODEL` | `false` / `BAAI/bge-reranker-base` | Reserved for optional M5 reranker |
| `RRF_K` / `TOP_K` / `CANDIDATE_K` | `60` / `5` / `20` | Hybrid retrieval parameters |
| `LLM_PROVIDER` | `mock` | Active provider (`mock` implemented; live adapters planned) |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `qwen-fast:latest` | Reserved for future Ollama adapter |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | unset | Reserved for future optional cloud adapters |

---

## 12. Testing & Quality Verification

All core tests run **100% offline** using synthetic fixtures and `MockLLMProvider`:

```powershell
# Run full offline test suite (standalone)
.\.venv\Scripts\pytest.exe -v

# Lint and formatting checks
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

**Latest verified status:**
- `pytest -v`: **227 passed, 1 skipped** (the OS-conditional symlink escape test in `tests/test_checksum.py` is skipped when Windows privileges disallow symlink creation)
- `ruff check .`: **All checks passed!**
- `ruff format --check .`: **All files formatted**

*(Note on Windows: running `pytest` standalone is recommended, as concurrent/chained runs with FAISS can intermittently trigger a Windows `_swigfaiss` DLL initialization error.)*

---

## 13. Project Limitations

- **No live LLM adapter yet:** Only `MockLLMProvider` is implemented; Ollama, OpenAI-compatible, and Gemini adapters are planned.
- **No real RBI corpus or benchmark ingested yet:** `data/raw/`, `data/index/`, and `data/eval/` are intentionally empty; no measured retrieval or faithfulness benchmark scores exist yet.
- **Citation validity metric gap:** `EvalRunReport.citation_validity_rate` is currently `None` (`N/A`) because `AnswerResponse` does not yet carry pre-strip inline `[C*]` marker counts.
- **No cross-encoder reranker or Streamlit UI yet:** `hybrid_rerank` and `app/streamlit_app.py` remain unimplemented.
- **No OCR:** Low-text/scanned PDF pages are flagged and skipped rather than OCR'd.
- **Uncalibrated thresholds:** `DEFAULT_MIN_DENSE_SCORE = 0.35` is a placeholder pending real benchmark calibration.
- **No `--allow-unverified` check yet:** Mentioned in `docs/EVALUATION_SPEC.md` but not yet enforced in `load_benchmark()`.
- **No automated PDF downloading:** Official RBI PDFs must be downloaded manually and verified by SHA-256 checksum.

---

## 14. Current Implementation Status & Roadmap

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **M0** | Environment setup, package scaffold, config, secret-redacting logging, exceptions | Complete |
| **M1** | Canonical Pydantic v2 models, JSON manifest loader, SHA-256 verification, PyMuPDF extraction, batch ingestion, page-scoped chunker | Complete |
| **M2** | RRF, `IndexManifest`, BM25 tokenizer/persistence/`SparseIndex`, FAISS `VectorStore`, lazy `Embedder`, index builder, `HybridRetriever` | Complete |
| **M3** | Evidence sufficiency gate, escaped prompt framing, deterministic citation validator, `LLMProvider` + `MockLLMProvider`, `GroundedGenerator`, `QueryPipeline` | Complete |
| **M4** | Single-page Streamlit interactive UI (`app/streamlit_app.py`, `localhost`) | Planned |
| **M5** | Optional cross-encoder reranker (`retrieval/reranker.py`) with RRF fallback | Planned (P1) |
| **M6.1** | Pure evaluation metrics (`HitRate@K`, `Recall@K`, `Precision@K`, `MRR`, latency, abstention confusion counts) | Complete |
| **M6.2** | Benchmark JSONL loader, retrieval/full evaluation runners, atomic JSON/Markdown/CSV reporter | Complete |
| **M6.3** | Stdlib `argparse` CLI (`ingest`, `query`, `eval`) | Complete |
| **M7** | Live LLM adapter (Ollama / cloud), real verified RBI corpus + benchmark, pre-strip citation validity counts, final audit | Planned |

---

## 15. Legal & Regulatory Disclaimer

RegulatoryLens is an **independent, open-source research and portfolio MVP** built for educational exploration and retrieval engineering demonstration. It is **not** affiliated with, endorsed by, or maintained by the Reserve Bank of India (RBI).

- Always verify regulatory obligations directly against the official primary PDF published on [rbi.org.in](https://www.rbi.org.in/).
- Outputs do **not** constitute legal, financial, or compliance advice.
- Document status, amendments, and effective dates reflect only the local corpus snapshot metadata and may be outdated.

---

## Canonical Documentation

- [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md) — Scope, requirements, and non-goals
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, data contracts, import boundaries, and security
- [docs/DECISIONS.md](docs/DECISIONS.md) — Architectural Decision Records
- [docs/DATA_AND_EVALUATION.md](docs/DATA_AND_EVALUATION.md) — Official RBI source verification and versioning policy
- [docs/EVALUATION_SPEC.md](docs/EVALUATION_SPEC.md) — Reproducible benchmark schema and metric definitions
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Milestones, acceptance criteria, and test plan
- [docs/CORPUS_CANDIDATES.md](docs/CORPUS_CANDIDATES.md) — Official RBI candidate shortlist (pending manual PDF download)
- [AGENTS.md](AGENTS.md) — Engineering and safety rules for coding agents
