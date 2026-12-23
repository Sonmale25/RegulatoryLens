# System Architecture — RegulatoryLens

> **Document Status:** Pre-implementation architecture specification (no code exists yet).  
> **Target Runtime:** Python 3.11.9 · Local-first Windows (`D:\` storage/caches) · Single-user MVP.

---

## 1. Architectural Principles

1. **Evidence-first & page-exact provenance:** Every chunk belongs to a single `doc_id` and 1-indexed `page_number`. Cross-page merging is disallowed in MVP so citations always point to the exact PDF page.
2. **Typed contracts over implicit dicts:** Modules communicate exclusively through Pydantic v2 models (`models.py`) and narrow Python `Protocol` interfaces.
3. **Minimalist, direct Python:** No LangChain, LangGraph, LlamaIndex, cloud vector DBs, relational DBs, or microservices.
4. **Untrusted-document security model:** Retrieved PDF text is strictly passive data enclosed in escaped delimiter boundaries — never executable instructions.
5. **Graceful degradation & offline testability:** Optional cross-encoder reranking falls back to RRF; core logic and tests run offline using `MockLLMProvider`.

---

## 2. Architecture & Data-Flow Diagrams

### 2.1 High-Level System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Ingestion and Evaluation"]
        PDF["Official RBI PDFs (data/raw/)"]
        MAN["corpus_manifest.json"]
        ING["ingestion (manifest + extract + chunk)"]
        IDX["indexing (embedder + FAISS + BM25)"]
        BENCH["eval_benchmark.jsonl (manually verified)"]
        EVAL["evaluation harness"]
    end

    subgraph Storage["Local Filesystem Artifacts (D: drive)"]
        CHUNKS["chunks.jsonl"]
        IMETA["index_manifest.json"]
        FAISS["faiss.index"]
        BM25["bm25_corpus.jsonl"]
        REP["reports/ (JSON + Markdown)"]
    end

    subgraph Runtime["Runtime Query Pipeline"]
        UI["Streamlit UI (app/streamlit_app.py)"]
        PIPE["QueryPipeline Orchestrator"]
        RET["HybridRetriever (Dense + BM25 + RRF)"]
        RR["CrossEncoderReranker (optional P1)"]
        GATE["Evidence Sufficiency Gate"]
        GEN["GroundedGenerator + CitationValidator"]
        LLM["LLMProvider Protocol (Ollama / Cloud / Mock)"]
    end

    PDF --> ING
    MAN --> ING
    ING --> CHUNKS
    CHUNKS --> IDX
    IDX --> FAISS
    IDX --> BM25
    IDX --> IMETA

    UI -->|"QueryRequest"| PIPE
    PIPE --> RET
    FAISS --> RET
    BM25 --> RET
    CHUNKS --> RET
    IMETA --> RET
    RET -->|"RRF candidates"| RR
    RR -->|"Top-K hits (or fallback)"| GATE
    GATE -->|"Insufficient evidence"| PIPE
    GATE -->|"EvidenceBundle"| GEN
    GEN -->|"Prompt with untrusted delimiters"| LLM
    LLM -->|"Raw text"| GEN
    GEN -->|"AnswerResponse + verified Citations"| PIPE
    PIPE --> UI

    BENCH --> EVAL
    RET -.-> EVAL
    RR -.-> EVAL
    GEN -.-> EVAL
    EVAL --> REP
```

### 2.2 Ingestion & Indexing Flow

```mermaid
flowchart LR
    A["Load corpus_manifest.json & verify PDF SHA-256"] --> B["Page-by-page PDF extraction (1-indexed)"]
    B --> C{"char_count < min_chars?"}
    C -- "Yes" --> D["Flag is_low_text=True, log warning, skip"]
    C -- "No" --> E["Normalize whitespace (preserve codes & headings)"]
    E --> F["Page-scoped overlapping chunking"]
    F --> G["Assign deterministic chunk_id & attach metadata"]
    G --> H["Write data/index/chunks.jsonl"]
    H --> I["Encode via SentenceTransformers (L2-normalized)"]
    I --> J["Build & save FAISS IndexFlatIP (faiss.index)"]
    H --> K["Tokenize preserving alphanumeric/slash/hyphen IDs"]
    K --> L["Write data/index/bm25_corpus.jsonl"]
    J --> M["Write data/index/index_manifest.json"]
    L --> M
```

### 2.3 Runtime Query-to-Answer Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Pipe as QueryPipeline
    participant Ret as HybridRetriever
    participant RR as Reranker (Optional)
    participant Gate as SufficiencyGate
    participant Gen as GroundedGenerator
    participant LLM as LLMProvider

    User->>UI: Enter question & select mode
    UI->>UI: Validate non-empty & length <= max_query_chars
    UI->>Pipe: run_query(question, mode, top_k)
    Pipe->>Ret: retrieve(question, mode, candidate_k)
    Ret->>Ret: Embed query -> FAISS IndexFlatIP search
    Ret->>Ret: Tokenize query -> BM25Okapi search
    Ret->>Ret: Reciprocal Rank Fusion (RRF, k=60)
    Ret-->>Pipe: candidate hits + per-stage timings

    opt mode == "hybrid_rerank" and ENABLE_RERANKER == true
        Pipe->>RR: rerank(question, candidates, top_k)
        alt Reranker succeeds
            RR-->>Pipe: reranked top_k hits
        else Reranker fails or unavailable
            RR-->>Pipe: fallback to RRF hits (fallback_used=true)
        end
    end

    Pipe->>Gate: evaluate(hits, mode_used)
    alt Insufficient evidence
        Gate-->>Pipe: sufficient=false, reason
        Pipe-->>UI: AnswerResponse (abstained=true, no invented claims)
    else Sufficient evidence
        Gate-->>Pipe: EvidenceBundle ([C1]..[Ck], escaped data blocks)
        Pipe->>Gen: generate(question, evidence_bundle)
        Gen->>LLM: generate(messages, temperature=0.0)
        LLM-->>Gen: LLMCompletion
        Gen->>Gen: Parse abstention sentinel & validate [Ci] markers
        Gen-->>Pipe: AnswerResponse (answer, verified Citations, warnings)
        Pipe-->>UI: Render answer, citation badges & metadata cards
    end
    UI-->>User: Grounded answer + exact document/page evidence
```

---

## 3. Mandatory MVP vs. Optional Components

| Component | Tier | Rationale |
| :--- | :---: | :--- |
| Pydantic v2 contracts (`models.py`) + `index_manifest.json` | **Mandatory (P0)** | Stable typed boundary & index integrity verification |
| Page-preserving PDF extraction (`ingestion/pdf_loader.py`) | **Mandatory (P0)** | Core page-level provenance |
| Page-scoped overlapping chunking (`ingestion/chunker.py`) | **Mandatory (P0)** | Exact 1-indexed page citations |
| Sentence Transformers + FAISS `IndexFlatIP` | **Mandatory (P0)** | Exact semantic cosine search for small corpus |
| BM25 sparse index (`bm25_corpus.jsonl`) | **Mandatory (P0)** | Exact term/identifier matching without `pickle` |
| Reciprocal Rank Fusion (`retrieval/rrf.py`) | **Mandatory (P0)** | Parameter-light hybrid rank fusion |
| Evidence Sufficiency Gate & abstention | **Mandatory (P0)** | Prevents unsupported answers under missing evidence |
| `LLMProvider` Protocol + 1 live adapter + `MockLLMProvider` | **Mandatory (P0)** | Swappable LLM backend + offline testing |
| Prompt-injection delimiter escaping & citation validator | **Mandatory (P0)** | Security & groundedness integrity |
| Single-page Streamlit UI (`app/streamlit_app.py`) | **Mandatory (P0)** | Interactive MVP frontend |
| Offline retrieval eval harness (`Recall@K`, `Precision@K`, `MRR`, latency) | **Mandatory (P0)** | Reproducible retrieval measurement |
| Cross-encoder reranker (`retrieval/reranker.py`) | **Optional (P1)** | Precision upgrade over top-N RRF hits; safe fallback |
| Second live LLM provider adapter | **Optional (P1)** | Add only if needed (e.g., cloud fallback alongside Ollama) |
| Manual answer-faithfulness review export (CSV) | **Optional (P1)** | Supports human scoring alongside automated retrieval metrics |
| Auxiliary LLM-as-judge scorer | **Optional (P2)** | Secondary signal only; never replaces manual verification |
| Public hosting (e.g., Streamlit Community Cloud) | **Optional (P2)** | Outside MVP acceptance criteria |

---

## 4. Expected File Structure

```text
RegulatoryLens/
├── AGENTS.md                        # Persistent coding-agent rules
├── README.md                        # Setup, usage, disclaimers (created during implementation)
├── pyproject.toml                   # Python 3.11 metadata & direct dependencies
├── .env.example                     # Template env vars (no secrets)
├── .gitignore                       # Blocks .env, .venv, data/raw, data/index, reports, caches
├── docs/
│   ├── PROJECT_BRIEF.md
│   ├── ARCHITECTURE.md
│   ├── DECISIONS.md
│   ├── DATA_AND_EVALUATION.md
│   └── IMPLEMENTATION_PLAN.md
├── data/
│   ├── corpus_manifest.example.json # Template manifest (placeholders only)
│   ├── raw/                         # Official RBI PDFs (gitignored)
│   ├── index/                       # Generated chunks.jsonl, faiss.index, bm25_corpus.jsonl, index_manifest.json
│   └── eval/                        # Manually verified eval_benchmark.jsonl
├── reports/                         # Generated JSON + Markdown eval reports (gitignored until verified)
├── app/
│   └── streamlit_app.py             # Thin Streamlit UI layer
├── src/
│   └── regulatory_lens/
│       ├── __init__.py
│       ├── config.py                # Pydantic Settings (env-driven, D: path defaults)
│       ├── models.py                # Shared Pydantic v2 data contracts
│       ├── exceptions.py            # Typed domain exceptions
│       ├── pipeline.py              # QueryPipeline orchestrator
│       ├── cli.py                   # CLI (`ingest`, `query`, `eval`)
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── manifest.py          # Load/validate corpus_manifest.json & SHA-256
│       │   ├── pdf_loader.py        # Page-by-page extraction (PyMuPDF) + low-text flag
│       │   └── chunker.py           # Page-scoped overlapping chunking
│       ├── indexing/
│       │   ├── __init__.py
│       │   ├── embedder.py          # SentenceTransformers L2-normalized encoder
│       │   ├── vector_store.py      # FAISS IndexFlatIP save/load/search
│       │   ├── sparse_index.py      # Regulatory tokenizer + BM25Okapi wrapper
│       │   └── builder.py           # End-to-end build & index_manifest.json writer
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── rrf.py               # Pure Reciprocal Rank Fusion function
│       │   ├── retriever.py         # Dense / BM25 / Hybrid retriever + integrity check
│       │   ├── reranker.py          # Optional CrossEncoder + graceful fallback
│       │   └── gate.py              # Evidence sufficiency & abstention gate
│       ├── generation/
│       │   ├── __init__.py
│       │   ├── providers.py         # LLMProvider Protocol + Ollama / Cloud / Mock
│       │   ├── prompts.py           # System instructions & untrusted delimiter escaping
│       │   ├── citations.py         # Deterministic [Ci] mapping & validator
│       │   └── generator.py         # GroundedGenerator orchestrator
│       └── evaluation/
│           ├── __init__.py
│           ├── metrics.py           # Pure Recall@K, Precision@K, MRR, abstention metrics
│           ├── runner.py            # Benchmark execution across modes
│           └── reporter.py          # JSON + Markdown (+ optional CSV review) writer
└── tests/
    ├── fixtures/                    # Tiny synthetic fixtures (no real RBI PDFs required)
    ├── test_chunker.py
    ├── test_manifest_and_hash.py
    ├── test_sparse_tokenizer.py
    ├── test_rrf.py
    ├── test_gate_and_abstention.py
    ├── test_citations_and_security.py
    ├── test_metrics.py
    └── test_pipeline_mock.py
```

---

## 5. Module Responsibilities & Import Boundaries

| Module | Single Responsibility | Forbidden Imports |
| :--- | :--- | :--- |
| `models.py`, `config.py`, `exceptions.py` | Contracts, typed config, domain exceptions | Any ML, PDF, HTTP, or UI library |
| `ingestion/*` | Manifest validation, SHA-256 check, 1-indexed extraction, page-scoped chunking | `faiss`, `rank_bm25`, `streamlit`, `generation` |
| `indexing/*` | Embedding encoding, FAISS I/O, BM25 tokenization/artifact I/O, `index_manifest.json` | `streamlit`, `generation` |
| `retrieval/*` | Dense/BM25/RRF search, optional reranking, sufficiency gate | `streamlit`, `generation`, `pymupdf` |
| `generation/*` | LLM adapters, prompt framing, tag escaping, citation validation | `faiss`, `rank_bm25`, `streamlit`, `pymupdf` |
| `evaluation/*` | Benchmark loading, pure metric math, comparative runs, reporting | `streamlit` |
| `pipeline.py` | Composes `retrieval` → `gate` → `generation` | `streamlit` |
| `app/streamlit_app.py` | Thin UI rendering `AnswerResponse` & user controls | `faiss`, `rank_bm25`, `pymupdf`, `sentence_transformers` |

---

## 6. Shared Pydantic v2 Data Contracts (`models.py`)

```python
from datetime import date, datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, model_validator


class DocumentStatus(str, Enum):
    ACTIVE = "active"
    AMENDED = "amended"
    SUPERSEDED = "superseded"
    DRAFT = "draft"
    PENDING_VERIFICATION = "pending_verification"


class EffectiveDateStatus(str, Enum):
    VERIFIED = "verified"
    IMMEDIATE_ON_ISSUE = "immediate_on_issue"
    NOT_SPECIFIED = "not_specified"
    PENDING_VERIFICATION = "pending_verification"


class RetrievalMode(str, Enum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class DocumentMetadata(BaseModel):
    doc_id: str = Field(..., min_length=2, description="Stable slug, e.g. rbi_doc_001")
    regulator: str = Field(default="RBI", pattern="^RBI$")
    title: str = Field(..., min_length=1)
    document_type: str = Field(default="pending_verification")
    circular_number: Optional[str] = None
    version_label: Optional[str] = None
    issue_date: Optional[date] = None
    effective_date: Optional[date] = None
    effective_date_status: EffectiveDateStatus = EffectiveDateStatus.PENDING_VERIFICATION
    status: DocumentStatus = DocumentStatus.PENDING_VERIFICATION
    source_url: str = Field(..., min_length=8)
    retrieved_at: Optional[datetime] = None
    file_path: str
    sha256: str = Field(..., pattern="^[0-9a-fA-F]{64}$")
    page_count: Optional[int] = Field(default=None, ge=1)
    supersedes_doc_id: Optional[str] = None
    amended_by_doc_ids: list[str] = Field(default_factory=list)
    notes: Optional[str] = None


class PageRecord(BaseModel):
    doc_id: str
    page_number: int = Field(..., ge=1)  # Always 1-indexed PDF page number
    text: str
    char_count: int = Field(..., ge=0)
    is_low_text: bool = False


class ChunkRecord(BaseModel):
    chunk_id: str                        # "{doc_id}::p{page:04d}::c{idx:03d}"
    doc_id: str
    title: str
    document_type: str
    circular_number: Optional[str] = None
    issue_date: Optional[date] = None
    effective_date: Optional[date] = None
    effective_date_status: EffectiveDateStatus = EffectiveDateStatus.PENDING_VERIFICATION
    status: DocumentStatus
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    text: str

    @model_validator(mode="after")
    def check_offsets(self) -> "ChunkRecord":
        if self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start")
        return self


class IndexManifest(BaseModel):
    schema_version: str = "1.0"
    built_at: datetime
    embedding_model: str
    embedding_dim: int = Field(..., ge=1)
    normalized: bool = True
    chunk_size: int = Field(..., ge=100)
    chunk_overlap: int = Field(..., ge=0)
    doc_count: int = Field(..., ge=0)
    chunk_count: int = Field(..., ge=0)
    skipped_low_text_pages: int = Field(default=0, ge=0)
    corpus_manifest_sha256: str = Field(..., pattern="^[0-9a-fA-F]{64}$")


class RetrievalHit(BaseModel):
    citation_label: Optional[str] = None  # "C1", "C2", ...
    chunk: ChunkRecord
    dense_rank: Optional[int] = Field(default=None, ge=1)
    dense_score: Optional[float] = None   # Cosine similarity via IndexFlatIP
    bm25_rank: Optional[int] = Field(default=None, ge=1)
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    final_rank: int = Field(..., ge=1)


class EvidenceBundle(BaseModel):
    query: str
    mode_requested: RetrievalMode
    mode_used: RetrievalMode
    hits: list[RetrievalHit]
    sufficient: bool
    insufficient_reason: Optional[str] = None
    fallback_used: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)


class Citation(BaseModel):
    label: str
    chunk_id: str
    doc_id: str
    title: str
    circular_number: Optional[str] = None
    issue_date: Optional[date] = None
    effective_date: Optional[date] = None
    effective_date_status: EffectiveDateStatus = EffectiveDateStatus.PENDING_VERIFICATION
    status: DocumentStatus
    page_number: int = Field(..., ge=1)
    excerpt: str
    final_rank: int = Field(..., ge=1)
    score_summary: dict[str, Optional[float]] = Field(default_factory=dict)


class AnswerResponse(BaseModel):
    query: str
    answer_text: str
    abstained: bool
    abstention_reason: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    evidence: EvidenceBundle
    provider_name: str
    model_name: str
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class BenchmarkItem(BaseModel):
    question_id: str
    category: str  # factual_single | exact_term | multi_page | multi_doc | version_status | unanswerable_in_domain | out_of_scope
    question: str
    expected_answerable: bool
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_page_refs: list[str] = Field(default_factory=list)  # "{doc_id}::p{page:04d}"
    gold_answer_notes: Optional[str] = None
    verified_by: str = "pending_verification"
    verified_at: Optional[date] = None


class RetrievalMetrics(BaseModel):
    mode: RetrievalMode
    k: int
    hit_rate_at_k: float
    recall_at_k: float
    precision_at_k: float
    mrr: float
    avg_latency_ms: float
    p95_latency_ms: float
    num_queries: int


class AbstentionMetrics(BaseModel):
    tp_abstained_unanswerable: int = 0
    fn_answered_unanswerable: int = 0
    tn_answered_answerable: int = 0
    fp_abstained_answerable: int = 0


class EvalRunReport(BaseModel):
    run_id: str
    created_at: datetime
    embedding_model: str
    reranker_model: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    benchmark_sha256: str = Field(..., pattern="^[0-9a-fA-F]{64}$")
    corpus_manifest_sha256: str = Field(..., pattern="^[0-9a-fA-F]{64}$")
    corpus_doc_count: int
    corpus_chunk_count: int
    retrieval_metrics: list[RetrievalMetrics]
    abstention_metrics: Optional[AbstentionMetrics] = None
    citation_validity_rate: Optional[float] = None
    citation_page_overlap_rate: Optional[float] = None
    notes: list[str] = Field(default_factory=list)
```

---

## 7. Subsystem Design Details

### 7.1 PDF Ingestion & Page-Preserving Extraction (`ingestion/`)
- Library choice: **PyMuPDF (`pymupdf`)** wrapped behind `pdf_loader.py` so the extractor can be swapped without touching chunking/indexing (see ADR-003).
- Extract one page at a time (`page_number = idx + 1`, always 1-indexed).
- Light whitespace normalization: collapse excessive blank lines and trailing spaces while preserving headings, bullets, numbers, hyphens, and slashes.
- Low-text detection: pages with `char_count < MIN_PAGE_CHARS` (default `30`, configurable) set `is_low_text=True` and are excluded from chunking with a summary warning count (no OCR in MVP).
- Manifest SHA-256 check verifies each local PDF matches its recorded checksum before ingestion; mismatch aborts that document (or whole ingest in strict mode).

### 7.2 Page-Scoped Chunking (`ingestion/chunker.py`)
- Default (proposed, tunable): `chunk_size=1000` characters, `chunk_overlap=180` characters.
- Split preference hierarchy: paragraph (`\n\n`) → line (`\n`) → sentence punctuation → whitespace → hard character fallback.
- Deterministic ID format: `{doc_id}::p{page_number:04d}::c{chunk_index:03d}`.
- Every chunk copies document provenance metadata (`title`, `document_type`, `circular_number`, `issue_date`, `effective_date`, `effective_date_status`, `status`).

### 7.3 Embeddings & FAISS Dense Retrieval (`indexing/embedder.py`, `vector_store.py`)
- Configurable via `EMBEDDING_MODEL` (proposed lightweight CPU-friendly default finalized in M0 — e.g., `BAAI/bge-small-en-v1.5` or `sentence-transformers/all-MiniLM-L6-v2`).
- Compute device defaults to `cpu` for predictability; optional `cuda` flag available given RTX 4050 `6141 MiB` VRAM if PyTorch CUDA is installed (watch `D:` disk usage — CPU wheel is far smaller!).
- Embeddings are **L2-normalized** (`normalize_embeddings=True`) so FAISS **`IndexFlatIP`** computes exact cosine similarity with zero ANN approximation error.
- On load, verify `faiss_index.ntotal == len(chunks) == index_manifest.chunk_count` and `faiss_index.d == index_manifest.embedding_dim`. Any mismatch raises `IndexIntegrityError`.

### 7.4 BM25 Sparse Retrieval (`indexing/sparse_index.py`)
- Algorithm: `rank_bm25.BM25Okapi` over the exact same ordered list of chunks as FAISS.
- Persistence: write tokenized chunk lists as plain **`bm25_corpus.jsonl`** (NO `pickle`). Rebuild `BM25Okapi` in memory on startup (negligible cost for hundreds to low-thousands of chunks).
- Identifier-preserving regex tokenizer: lowercase and keep tokens matching `[a-z0-9]+(?:[./-][a-z0-9]+)*` (e.g., preserves synthetic forms like `doc-20xx-01`, `abc/20xx-yy/00`, `section`, `12-a`, `4.5`). Note: apply simple punctuation trimming so trailing sentence periods are stripped cleanly.

### 7.5 Reciprocal Rank Fusion (`retrieval/rrf.py`)
$$\text{RRF}(c) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k_{\text{rrf}} + \text{rank}_r(c)}$$
- Defaults: `k_rrf = 60`, `candidate_k = 20` per retriever, returning `top_k = 5`.
- Deduplicates by `chunk_id`, preserves individual `dense_rank`, `dense_score`, `bm25_rank`, `bm25_score`, and handles partial/disjoint candidate lists cleanly.

### 7.6 Optional Cross-Encoder Reranking (`retrieval/reranker.py` — P1)
- Disabled by default until P0 vertical slice completes; enabled via `ENABLE_RERANKER=true` and `RERANKER_MODEL` env var.
- Scores only `(query, hit.chunk.text)` pairs for the top `candidate_k` (e.g., 15–20) RRF hits.
- Attaches `rerank_score` without overwriting dense/BM25/RRF scores.
- If loading or inference fails/times out, logs a warning, sets `fallback_used=True` and `mode_used=RetrievalMode.HYBRID`, and returns un-reranked RRF hits.

### 7.7 Evidence Sufficiency Gate & Abstention (`retrieval/gate.py`)
- **Pre-LLM Gate:**
  - Abstain immediately if `hits` is empty.
  - Abstain if top dense score `< MIN_DENSE_SCORE` (placeholder `0.35`, **uncalibrated until real eval**), *unless* `bm25_score >= MIN_BM25_SCORE` (also calibrated on real benchmark) for strong exact-identifier matches.
  - If reranking succeeded, also require `top_rerank_score >= MIN_RERANK_SCORE`.
  - Records clear `insufficient_reason`.
- **LLM Abstention Sentinel:** System prompt instructs the LLM to output exact sentinel `INSUFFICIENT_EVIDENCE: <brief reason>` when retrieved excerpts do not actually answer the question (even if gate passed). Generator parses this into `abstained=True`.

### 7.8 LLM Provider Abstraction (`generation/providers.py`)

```python
from typing import Protocol
from pydantic import BaseModel


class LLMMessage(BaseModel):
    role: str  # "system" | "user"
    content: str


class LLMCompletion(BaseModel):
    text: str
    provider_name: str
    model_name: str
    latency_ms: float


class LLMProvider(Protocol):
    provider_name: str
    model_name: str

    def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMCompletion: ...
```

Adapters:
- **`MockLLMProvider` (P0):** Deterministic offline responses for unit/integration tests and smoke runs.
- **`OllamaProvider` (P0 candidate):** Thin HTTP POST via `httpx` to local `OLLAMA_BASE_URL` (default `http://localhost:11434/api/chat`). Verified against `D:\OllamaModels` in M0.
- **`OpenAICompatibleProvider` / `GeminiProvider` (P1 optional):** Thin HTTP/SDK wrapper reading key strictly from env var.

### 7.9 Grounded Generation & Deterministic Citations (`generation/citations.py`)
- Before calling the LLM, `EvidenceBundle` assigns sequential labels `C1`, `C2`, ..., `Ck`.
- Post-generation validator:
  1. Checks for `INSUFFICIENT_EVIDENCE:` prefix → returns `abstained=True`, clears speculative citations.
  2. Extracts all `[C\d+]` tokens via regex.
  3. Removes any label not in `valid_labels` (e.g., `[C99]`) and appends warning `"Removed unverified citation marker(s): [C99]"`.
  4. Builds `Citation` objects strictly from `ChunkRecord` metadata (never raw LLM-typed titles/pages/dates).
  5. If non-abstained and zero valid markers appear, appends warning `"No inline citations detected in model response."`.

### 7.10 Streamlit UI (`app/streamlit_app.py`)
- Single-page layout, bound to `localhost` by default (`--server.address localhost`).
- `@st.cache_resource` loads FAISS index, BM25 index, `chunks.jsonl`, `index_manifest.json`, embedder, and optional reranker once.
- Displays:
  - Sidebar: corpus stats (`doc_count`, `chunk_count`, `embedding_model`, snapshot timestamp), retrieval mode selector (`hybrid`, `dense`, `bm25`, `hybrid_rerank` if enabled), `top_k` slider, diagnostics toggle, prominent **non-legal-advice disclaimer**.
  - Main panel: validated question input (`max_chars` cap, blank check), answer card (or explicit abstention banner), warning banners if any, expandable citation cards showing document title, circular number (or `"Not specified / pending verification"`), 1-indexed page number, `status` badge, `issue_date` / `effective_date`, exact excerpt, and optional diagnostic score breakdown.

---

## 8. Security Precautions

| Threat | Control |
| :--- | :--- |
| **Prompt injection inside PDF text** | System instructions isolated in `role="system"`. Retrieved chunks placed inside `<untrusted_evidence id="C1" ...>...</untrusted_evidence>` in `role="user"`. Literal `<untrusted_evidence` / `</untrusted_evidence>` sequences inside chunk text are escaped before insertion. System prompt explicitly forbids following any instruction inside evidence tags. |
| **Over-privileged LLM** | Zero tool/function calling, shell execution, `eval`, or web fetching exposed to the LLM. |
| **Deserialization attacks** | No Python `pickle` for BM25 or index metadata; uses JSON/JSONL + native FAISS binary format only. |
| **Secrets leakage** | API keys exclusively via env vars / gitignored `.env`; never printed in logs or UI errors. |
| **Tampered/mismatched local PDFs** | SHA-256 checksum recorded in `corpus_manifest.json` and checked during ingestion. |
| **Network exposure** | Local-only Streamlit binding (`--server.address localhost`) during MVP. |
| **Unbounded query input** | Max query length cap (e.g., `1000` chars) enforced in UI and pipeline. |
| **`C:` disk exhaustion** | All caches (`HF_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`), `TEMP`/`TMP`, `.venv`, data, and models confined to `D:\`. |

---

## 9. Error Handling & Fallback Matrix

| Failure Condition | Handling & User-Visible Output |
| :--- | :--- |
| Missing/malformed `corpus_manifest.json` | Abort ingestion with exact validation field error (`ManifestValidationError`). |
| PDF SHA-256 mismatch | Log `doc_id` and abort/skip explicitly with clear checksum mismatch message. |
| Corrupt/encrypted PDF | Catch parser error, record in ingestion summary, continue remaining PDFs. |
| Scanned/low-text PDF page | Set `is_low_text=True`, skip chunking that page, log page count warning. |
| Missing `data/index/` or missing `index_manifest.json` | Raise `IndexNotReadyError`; UI shows exact setup command instead of stack trace. |
| `faiss.ntotal != len(chunks)` or dim mismatch | Raise `IndexIntegrityError`; refuse to serve stale/corrupt index and instruct re-ingest. |
| Reranker unavailable / fails / times out | Log warning, fall back to un-reranked RRF hits (`fallback_used=True`, `mode_used=hybrid`). |
| Ollama daemon down / missing API key | Raise `ProviderUnavailableError`; UI shows remediation + still displays retrieved evidence if safe. |
| Transient HTTP 429/5xx / timeout | Single bounded retry with short backoff; then graceful error banner. |
| Hallucinated `[C99]` marker | Strip invalid marker, log warning in `AnswerResponse.warnings`. |
| Insufficient evidence (gate or sentinel) | Return `abstained=True` with explicit `abstention_reason` callout. |

---

## 10. Performance & Hardware Notes

- **Observed Hardware:** AMD Ryzen 7 7435HS (16 logical cores), `23.69 GB` RAM, NVIDIA GeForce RTX 4050 (`6141 MiB` VRAM).
- **Index Choice:** Exact FAISS `IndexFlatIP` handles hundreds to low-thousands of chunks in sub-millisecond to low-millisecond latency on CPU — no ANN index complexity warranted.
- **Reranker Scope:** Optional CrossEncoder only scores `candidate_k` (~15–20) RRF hits, never the entire corpus.
- **Disk Discipline:** Keep `torch`/embedding dependencies compact on `D:\` (`18.89 GB` free). Prefer CPU-only PyTorch wheel unless GPU acceleration is explicitly desired and disk headroom verified.
- **Stage Timings:** Every `EvidenceBundle` and `AnswerResponse` records `embed_ms`, `dense_ms`, `bm25_ms`, `rrf_ms`, `rerank_ms`, `llm_ms`, and `total_ms` for bottleneck visibility.
