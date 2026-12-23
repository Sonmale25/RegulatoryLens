# Architecture Decision Records — RegulatoryLens

> **Document Status:** Pre-implementation decision log. Decisions marked **[Proposed]** take effect once approved; revisit triggers define when to change course.

---

## ADR-001: Python 3.11 + `uv` Isolated Virtual Environment on `D:\`
- **Status:** Proposed
- **Context:** Inspected machine has Python 3.9, **3.11.9**, and 3.13, plus `uv`. Global Python 3.11 contains a broken user-site `pywin32.pth`. Crucially, **`C:` has `0.0 MB` free**, while `D:` has `18.89 GB` free (`TEMP`/`TMP` still default to `C:\` and `UV_CACHE_DIR` is unset).
- **Decision:** Explicitly pin Python 3.11.9, create `.venv` inside `D:\RegulatoryLens\.venv` via `uv`, and set `TEMP`, `TMP`, and `UV_CACHE_DIR` to directories under `D:\` during setup/runtime.
- **Alternatives:** Global pip install (pollutes environment, hits `pywin32.pth` warning); Conda (heavier disk footprint).
- **Consequences:** Fully isolated, reproducible environment that avoids `C:` disk-full crashes.

## ADR-002: Direct Modular Python Pipeline Over Heavy RAG Frameworks
- **Status:** Proposed
- **Context:** MVP must fit a single-day build, remain transparent, testable offline, and easy to inspect in a portfolio repo.
- **Decision:** Implement ingestion, chunking, retrieval, RRF, gating, prompting, and citation validation directly in Python 3.11 + Pydantic v2 without LangChain, LangGraph, or LlamaIndex.
- **Alternatives:** LangChain / LlamaIndex (faster boilerplate for huge ecosystems, but hides prompt/citation/retrieval behavior, bloats deps, and complicates debugging/unit tests).
- **Consequences:** Small dependency tree, 100% deterministic control over untrusted delimiters and citation mapping; minor extra boilerplate (~100–150 lines) that is cleaner and easier to maintain.

## ADR-003: PyMuPDF (`pymupdf`) Behind a Loader Boundary (No OCR in MVP)
- **Status:** Proposed
- **Context:** Official RBI PDFs are predominantly text-selectable, though some older annexes or tables may be scanned or complex.
- **Decision:** Use `pymupdf` (`import fitz` / `pymupdf`) for fast, accurate page-by-page extraction inside `ingestion/pdf_loader.py`, with low-text detection (`char_count < min_chars`) to flag and skip scanned pages.
- **Alternatives:** `pypdf` (pure Python, slightly slower and noisier spacing on dense columns); `pdfplumber` (great for structured table extraction, noticeably slower); Tesseract/EasyOCR (high complexity/latency, out of scope for 1-day MVP).
- **Consequences:** Fast ingestion with clean 1-indexed page preservation. Revisit table-aware `pdfplumber` extraction only if spot checks on selected RBI PDFs show severe table corruption.

## ADR-004: Page-Scoped Overlapping Chunking (No Cross-Page Merging)
- **Status:** Proposed
- **Context:** Evidence-first citations require knowing the exact PDF page supporting a claim.
- **Decision:** Chunk strictly within each single `page_number` using `chunk_size=1000` chars, `chunk_overlap=180` chars (tunable), paragraph → sentence → whitespace → hard fallback splitting.
- **Alternatives:** Cross-page sliding window (smoother paragraphs across breaks, but creates multi-page chunks that blur exact page attribution and complicate `gold_page_refs` scoring).
- **Consequences:** Guaranteed 1:1 `chunk_id` → `page_number` mapping. Revisit if multi-page tables/clauses frequently split mid-sentence in benchmark error analysis.

## ADR-005: L2-Normalized Sentence Transformers + FAISS `IndexFlatIP`
- **Status:** Proposed
- **Context:** Target corpus is 10–15 PDFs (hundreds to low-thousands of chunks) on a single local laptop.
- **Decision:** Encode chunks with a lightweight Sentence Transformers model (CPU-friendly default finalized in M0, e.g., `BAAI/bge-small-en-v1.5` or `sentence-transformers/all-MiniLM-L6-v2`), L2-normalize vectors, and store in exact FAISS `IndexFlatIP` (exact cosine similarity).
- **Alternatives:** Cloud vector DBs like Pinecone/Qdrant/Weaviate (unnecessary ops/keys/latency); ChromaDB (extra server/SQLite deps); HNSW/IVF ANN indices (unnecessary approximation for <10k chunks).
- **Consequences:** Zero external infra, exact deterministic nearest neighbors, negligible latency. Revisit ANN indexing only if corpus exceeds ~100k chunks.

## ADR-006: `BM25Okapi` Persisted as Tokenized JSONL (No `pickle`)
- **Status:** Proposed
- **Context:** Dense embeddings alone can miss exact circular codes, acronyms, numbers, or defined terms. Python `pickle` introduces arbitrary-code-execution risk on deserialization.
- **Decision:** Use `rank-bm25` (`BM25Okapi`) with an identifier-preserving regex tokenizer. Persist the tokenized corpus as plain `bm25_corpus.jsonl` and instantiate `BM25Okapi` in memory on startup.
- **Alternatives:** Pickled `BM25Okapi` object (unsafe pattern); SQLite FTS5 (solid alternative, slightly more query syntax handling needed for slashes/hyphens in codes).
- **Consequences:** Safe, inspectable artifact format with negligible startup time on MVP corpus size.

## ADR-007: Reciprocal Rank Fusion (RRF, `k=60`) for Hybrid Retrieval
- **Status:** Proposed
- **Context:** Dense cosine similarity and BM25 scores sit on incompatible scales and shift across queries.
- **Decision:** Combine top-`candidate_k` dense and sparse ranked lists using standard RRF (`1 / (60 + rank)`).
- **Alternatives:** Weighted linear score fusion (requires min-max/z-score normalization and fragile weight tuning per corpus).
- **Consequences:** Parameter-light, robust hybrid baseline that degrades gracefully even when one retriever returns partial or disjoint results.

## ADR-008: Optional Cross-Encoder Reranking Behind Config Flag with Fallback
- **Status:** Proposed (P1)
- **Context:** Cross-encoders improve top-K precision by jointly attending to query and passage, but add model download size and CPU latency.
- **Decision:** Keep reranking optional (`ENABLE_RERANKER=false` by default in initial P0 slice), run only on top-`candidate_k` (~15–20) RRF hits, and fall back silently (with `fallback_used=True`) to RRF hits on error/unavailable model.
- **Alternatives:** Mandatory reranking (blocks MVP if disk/latency/download issues occur); no reranking hook (harder to run ablation benchmark).
- **Consequences:** Fast, reliable P0 path plus clean `hybrid` vs `hybrid_rerank` ablation support.

## ADR-009: Provider-Agnostic `LLMProvider` Protocol (Local Ollama Candidate + `MockLLMProvider`)
- **Status:** Proposed
- **Context:** No cloud API keys are currently set in the shell environment; `ollama 0.40.18` is already installed at `D:\Ollama\ollama.exe` (`OLLAMA_MODELS=D:\OllamaModels`). Offline tests must run with zero external calls.
- **Decision:** Program against a narrow `LLMProvider` Protocol. Always build `MockLLMProvider` first (P0) for tests. Build `OllamaProvider` via lightweight `httpx` once `D:\OllamaModels` is verified in M0; optionally add a cloud OpenAI-compatible/Gemini adapter (P1) if user provides a key.
- **Alternatives:** Hardcoding one cloud SDK (locks project to billing/keys and breaks offline reproducibility).
- **Consequences:** Zero vendor lock-in, offline CI/testing, and instant switching via env vars.

## ADR-010: Dual Abstention Layer & Deterministic `[C1]` Citation Mapping
- **Status:** Proposed
- **Context:** LLMs hallucinate citations if asked to output document titles, URLs, or page numbers directly from memory/context.
- **Decision:** (1) Gate generation with a configurable pre-LLM evidence sufficiency check; (2) Instruct LLM to return `INSUFFICIENT_EVIDENCE:` when excerpts don't answer the question; (3) Assign short `[C1]`..`[Ck]` labels, validate post-hoc, strip fabricated markers, and populate all `Citation` fields strictly from `ChunkRecord` metadata.
- **Alternatives:** Trusting LLM-generated free-text citations (high hallucination risk).
- **Consequences:** Every rendered citation badge is provably tied to an actual retrieved chunk and page.

## ADR-011: `index_manifest.json` Integrity Sidecar
- **Status:** Proposed
- **Context:** Changing embedding model or chunking parameters without rebuilding FAISS/BM25 silently yields garbage retrieval or dimension crashes.
- **Decision:** Write `data/index/index_manifest.json` recording `embedding_model`, `embedding_dim`, `chunk_size`, `chunk_overlap`, `doc_count`, `chunk_count`, `skipped_low_text_pages`, `corpus_manifest_sha256`, and `built_at`. Verify on load.
- **Alternatives:** Unchecked binary index files (silent stale-index bugs).
- **Consequences:** Fails fast with actionable re-index instructions when artifacts diverge.

## ADR-012: Single-Page Streamlit UI (Local-First)
- **Status:** Proposed
- **Context:** MVP needs a clean interactive demo within 1 day without spending hours on React/FastAPI plumbing.
- **Decision:** Build `app/streamlit_app.py` as a thin UI layer over `QueryPipeline`, bound to `localhost`.
- **Alternatives:** FastAPI + React/Next.js (far heavier build time for single-day MVP); CLI-only (less accessible for portfolio demos).
- **Consequences:** Fast delivery; clean `pipeline.py` separation allows adding FastAPI later without rewriting core logic.

## ADR-013: Untrusted-Data Delimiter Framing & Escaping
- **Status:** Proposed
- **Context:** Even authoritative PDFs may contain embedded notes, copied third-party content, or adversarial test fixtures trying to hijack LLM instructions.
- **Decision:** Enclose retrieved chunks inside `<untrusted_evidence id="C1">...</untrusted_evidence>`, escape any literal tag occurrences inside chunk text, keep system prompt strictly separate, and expose zero LLM tool-calling surface.
- **Alternatives:** Naive string concatenation of retrieved text into the prompt (vulnerable to prompt injection).
- **Consequences:** Low-cost, defense-in-depth hardening verified by an offline unit test.

## ADR-014: Disk & Cache Placement Policy (`D:\` Only)
- **Status:** Accepted (Hardware Constraint)
- **Context:** Observed `C:` free space is `0.0 MB`, `D:` free space is `18.89 GB`. `HF_HOME`, `PIP_CACHE_DIR`, and `OLLAMA_MODELS` already point to `D:\`, while `TEMP`, `TMP`, and `UV_CACHE_DIR` do not.
- **Decision:** Never write `.venv`, caches, temp files, models, raw PDFs, or indices to `C:\`. Redirect `TEMP`, `TMP`, and `UV_CACHE_DIR` to `D:\` before running installs or downloads, and prefer compact dependencies (CPU PyTorch wheel unless CUDA explicitly approved).
- **Alternatives:** None — writes to `C:` fail immediately with disk-full errors.
- **Consequences:** Reliable installs and runs on the current machine.
