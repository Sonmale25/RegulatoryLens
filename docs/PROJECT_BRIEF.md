# Project Brief — RegulatoryLens

> **Document Status:** Pre-implementation engineering plan (no application code, corpus PDFs, installed packages, or evaluation results exist yet).  
> **Last Updated:** 2026-12-23  
> **Epistemic Tags:** **[Observed]** verified on local machine · **[Proposed]** design choice for MVP · **[Pending Verification]** requires manual confirmation before or during implementation.

---

## 1. Executive Summary

**RegulatoryLens** is an evidence-first regulatory intelligence Retrieval-Augmented Generation (RAG) system focused exclusively on official **Reserve Bank of India (RBI)** documents. Users ask natural-language questions; the system retrieves supporting passages using hybrid dense + sparse retrieval, evaluates evidence sufficiency, generates a grounded answer with **document-level and 1-indexed page-level citations**, and **explicitly abstains** when the indexed corpus lacks sufficient supporting evidence.

The MVP is scoped to fit a **single-day build (~5–6 focused hours)** as a portfolio/research engineering project in modular Python 3.11. It is **not** a production banking compliance platform and provides **no** legal, regulatory, or compliance advice.

---

## 2. Problem Statement & Motivation

Official RBI regulatory documents (Master Directions, Master Circulars, Notifications, FAQs) are long, dense PDFs containing exact identifiers, thresholds, definitions, and version/amendment trails. Three failure modes motivate RegulatoryLens:

1. **High lookup friction:** Locating a specific clause, exception, or exact identifier across dozens of pages and multiple PDFs is slow with manual keyword search alone.
2. **Low trust in general-purpose LLMs:** Unconstrained chat models paraphrase imprecisely, mix outdated and current rules, omit exact page citations, or fabricate plausible-sounding regulatory clauses.
3. **Silent failure under missing evidence:** When a question falls outside the indexed documents, typical assistants respond confidently instead of abstaining.

RegulatoryLens addresses these by treating **page-level provenance, hybrid retrieval measurement, explicit abstention, and prompt-injection safety** as first-class engineering requirements.

---

## 3. Target Users & Key Use Cases

| User Persona | Context | Core Need |
| :--- | :--- | :--- |
| **Fintech / Banking Analysts (Primary Simulated User)** | Exploring policy/product questions against official RBI publications | Fast clause lookup with exact document ID, status, and page reference to verify in the primary PDF |
| **Students & Compliance Learners** | Studying Indian banking/financial regulation | Concise, source-grounded explanations linked to primary passages |
| **Technical Reviewers / Hiring Managers** | Evaluating RAG & software engineering rigor | Clean modular repo, typed contracts, transparent benchmarks, honest failure analysis |

**Key Use Cases:**
1. **Direct Regulatory Lookup:** Single-document factual query returning a concise answer with `[C1]` citation mapped to document title, ID, status, and PDF page number.
2. **Exact-Identifier / Term Query:** Query referencing acronyms, circular identifiers, or exact defined phrases where BM25 reinforces semantic search.
3. **Multi-Passage Synthesis:** Answer synthesized from multiple retrieved pages/documents, citing each supporting excerpt separately.
4. **Evidence Inspection:** User expands citation cards in Streamlit to inspect exact quoted excerpts, version/effective-date status, and retrieval scores.
5. **Graceful Abstention:** Out-of-scope (e.g., non-RBI regulators), unindexed circulars, or speculative legal questions trigger explicit abstention with no fabricated claims or citations.
6. **Reproducible Retrieval Benchmarking:** Offline CLI compares `dense`, `bm25` (diagnostic), `hybrid` (RRF), and optional `hybrid_rerank` over a manually verified benchmark.

---

## 4. Scope: Mandatory MVP vs. Optional vs. Out of Scope

### 4.1 Mandatory MVP (Single-Day Build — P0)

- Official **RBI** text-selectable PDFs only (target: **10–15 manually verified documents**).
- Local `corpus_manifest.json` registration with SHA-256 checksum, official source verification metadata, version/status, and effective-date fields.
- Page-preserving PDF extraction (1-indexed `page_number`) with low-text/scanned-page detection and warning.
- Page-scoped overlapping chunking (no cross-page merging in MVP) with deterministic `chunk_id`s.
- Dense retrieval via Sentence Transformers (L2-normalized embeddings) + FAISS `IndexFlatIP`.
- Sparse lexical retrieval via `rank-bm25` (`BM25Okapi`) persisted as tokenized JSONL (no `pickle`).
- Hybrid retrieval via Reciprocal Rank Fusion (RRF, default `k=60`).
- Evidence sufficiency gate + explicit abstention behavior (both pre-LLM gate and LLM abstention sentinel).
- Provider-agnostic `LLMProvider` Protocol + **one** live local/cloud adapter + deterministic `MockLLMProvider` for offline tests.
- Grounded generation with untrusted-document prompt-injection delimiters, boundary escaping, and deterministic `[C1]` citation validation.
- Single-page Streamlit UI displaying answers, abstention notices, citation cards, metadata status, and retrieval mode selector.
- Offline reproducible evaluation CLI computing `Recall@K`, `Precision@K`, `MRR`, latency, and abstention confusion counts on a manually verified benchmark.
- Offline unit/integration test suite (`pytest`) and reproducible local setup documentation.

### 4.2 Optional Enhancements (P1 / P2)

- **P1:** Cross-encoder reranker (`ENABLE_RERANKER=true`) over top-N RRF candidates with safe fallback to un-reranked RRF.
- **P1:** Second live `LLMProvider` adapter (e.g., cloud OpenAI-compatible or Gemini API alongside local Ollama).
- **P1:** Corpus status/version visual filter or side-by-side mode comparison in Streamlit.
- **P1:** Answer-quality manual review CSV export from evaluation runs.
- **P2:** Auxiliary LLM-as-judge faithfulness scoring (always labeled non-gold, secondary to human audit).
- **P2:** Public cloud deployment (not required for MVP acceptance).

### 4.3 Out of Scope (MVP)

- Regulators other than RBI (e.g., SEBI, IRDAI, PFRDA, MCA, Basel Committee).
- Automated web scraping or continuous monitoring of RBI portals.
- OCR pipeline for scanned/image-only PDFs (MVP detects, flags, and skips low-text pages).
- User auth, RBAC, multi-tenancy, cloud vector DBs (Pinecone, Qdrant, Weaviate, Milvus), or relational DBs.
- LangChain, LangGraph, LlamaIndex, agentic loops, microservices, Docker clusters, or Kubernetes.
- Legal advice, compliance sign-off, or production SLA guarantees.

---

## 5. Summary of Functional & Non-Functional Requirements

*(Detailed module design, contracts, error handling, and security controls live in [ARCHITECTURE.md](./ARCHITECTURE.md); acceptance checklist and test cases live in [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md).)*

### 5.1 Functional Requirements (FR)

| ID | Priority | Requirement |
| :--- | :---: | :--- |
| **FR-001** | P0 | Validate `corpus_manifest.json` against `DocumentMetadata` Pydantic model, including SHA-256 verification. |
| **FR-002** | P0 | Extract PDF text page-by-page preserving 1-indexed `page_number`; detect and skip low-text/scanned pages with warning. |
| **FR-003** | P0 | Chunk strictly within page boundaries with deterministic `chunk_id`s and copied provenance metadata. |
| **FR-004** | P0 | Build & persist L2-normalized Sentence Transformers embeddings in FAISS `IndexFlatIP` with `index_manifest.json` integrity check. |
| **FR-005** | P0 | Build & persist BM25 sparse corpus as tokenized JSONL aligned 1:1 with `chunks.jsonl` using identifier-preserving tokenization. |
| **FR-006** | P0 | Execute `dense`, `bm25`, and `hybrid` (RRF) retrieval returning typed `RetrievalHit` records with per-stage ranks/scores. |
| **FR-007** | P1 | Support optional cross-encoder reranking (`hybrid_rerank`) with automatic fallback to RRF on error/unavailable model. |
| **FR-008** | P0 | Apply evidence sufficiency gate before LLM call and parse LLM abstention sentinel into `abstained=True`. |
| **FR-009** | P0 | Use interchangeable `LLMProvider` protocol (Ollama / optional cloud API / `MockLLMProvider`). |
| **FR-010** | P0 | Generate answers strictly from supplied passages with `[C1]` markers mapped deterministically to `Citation` objects; strip fabricated markers. |
| **FR-011** | P0 | Wrap retrieved chunks in untrusted-data XML-like delimiters with boundary escaping and anti-injection system instructions. |
| **FR-012** | P0 | Provide single-page Streamlit UI with cached index loading, query validation, mode selector, answer/abstention display, and expandable evidence cards. |
| **FR-013** | P1 | Display document `status`, `issue_date`, `effective_date` (or `"Not specified / pending verification"`), and `circular_number` on citation cards. |
| **FR-014** | P0 | Provide offline CLI eval harness (`--retrieval-only` supported) outputting JSON + Markdown reports with `Recall@K`, `Precision@K`, `MRR`, latency. |
| **FR-015** | P1 | Record abstention confusion matrix (`TP/FP/TN/FN`), citation validity/page-overlap, and manual review sheet export. |

### 5.2 Non-Functional Requirements (NFR)

| ID | Priority | Category | Requirement |
| :--- | :---: | :--- | :--- |
| **NFR-001** | P0 | **Modularity** | Strict module separation connected via Pydantic v2 models & Protocols; zero `streamlit` imports in `src/regulatory_lens/`. |
| **NFR-002** | P0 | **Reproducibility** | Clean Python 3.11 venv setup on `D:\` with pinned/bounded dependencies, recorded model IDs, and deterministic IDs/reports. |
| **NFR-003** | P0 | **Minimalism** | No LangChain/LangGraph/LlamaIndex, no cloud DBs, no `pickle` serialization of untrusted artifacts. |
| **NFR-004** | P0 | **Type Safety** | Type annotations on public APIs and Pydantic v2 validation across module boundaries. |
| **NFR-005** | P1 | **Latency** | **Proposed unmeasured target:** Retrieval-only (`hybrid`, no rerank) < 1.5 s/query on warm index (~10–15 docs); per-stage timings logged in ms. |
| **NFR-006** | P0 | **Security** | Secrets via env/gitignored `.env` only; untrusted-context framing; Streamlit bound to `localhost` by default. |
| **NFR-007** | P0 | **Transparency** | Prominent non-legal-advice disclaimer in UI and README; no fabricated metrics, URLs, or regulatory claims. |
| **NFR-008** | P0 | **Testability** | Core logic tested 100% offline via `pytest`, synthetic fixtures, and `MockLLMProvider`. |
| **NFR-009** | P1 | **Observability** | Per-stage timings (`embed_ms`, `dense_ms`, `bm25_ms`, `rrf_ms`, `rerank_ms`, `llm_ms`, `total_ms`) and retrieval diagnostics. |
| **NFR-010** | P1 | **Degradation** | Optional component failures (reranker, missing optional date, judge) degrade cleanly with visible warnings. |

---

## 6. Success Criteria

No implementation or benchmark results exist yet. The MVP succeeds when:
1. End-to-end grounded Q&A works in Streamlit with exact document + 1-indexed page citations.
2. Spot checks and unit tests confirm every citation resolves to the exact source PDF page.
3. `dense`, `bm25`, `hybrid`, and (if enabled) `hybrid_rerank` run reproducibly over the same indexed corpus snapshot.
4. Verified unanswerable/out-of-scope benchmark questions trigger explicit abstention without invented rules or citations.
5. One CLI command produces genuine JSON + Markdown evaluation reports with `Recall@K`, `Precision@K`, `MRR`, and latency.
6. Prompt-injection unit test fixture confirms embedded document instructions cannot break boundary delimiters or alter system rules.
7. A fresh Python 3.11 virtual environment reproduces install → test → ingest → eval → Streamlit from documented commands.

---

## 7. Observed Environment Baseline (Inspected 2026-12-23)

| Item | Status | Observed Value |
| :--- | :---: | :--- |
| **OS / Shell** | Observed | Windows, PowerShell 5.1 |
| **Workspace** | Observed | `D:\RegulatoryLens` (only planning docs; no `.git`, no `src/`, no `.venv`, no PDFs) |
| **Python 3.11** | Observed | `Python 3.11.9` at `C:\Program Files\Python311\python.exe` (Python 3.9 and 3.13 also present — pin 3.11 explicitly) |
| **Package Managers** | Observed | `pip 24.0`; `uv` at `C:\Users\Pranav sonmale\.local\bin\uv.exe` |
| **Global 3.11 Packages** | Observed | Minimal (`pip 24.0`, `setuptools 65.5.0`); none of the RAG/UI packages installed yet |
| **Environment Anomaly** | Observed | Broken `pywin32.pth` in user-site `AppData\Roaming\Python\Python311\site-packages` (avoided inside isolated `.venv`) |
| **Git** | Observed | `git 2.50.1.windows.1` (repo not initialized yet) |
| **CPU / RAM** | Observed | AMD Ryzen 7 7435HS (16 logical processors), `23.69 GB` RAM |
| **GPU** | Observed | NVIDIA GeForce RTX 4050 Laptop GPU, `6141 MiB` VRAM, driver `591.66` |
| **Disk Space** | Observed | **`C:` = `0.0 MB` free (CRITICAL!)** · `D:` = `18.89 GB` (`19,343.6 MB`) free |
| **Cache / Temp Env Vars** | Observed | `HF_HOME`, `PIP_CACHE_DIR`, `OLLAMA_MODELS` already point to `D:\`; **`UV_CACHE_DIR` is unset**; **`TEMP`/`TMP` still point to `C:\`** |
| **Local LLM (Ollama)** | Observed | `ollama 0.40.18` installed at `D:\Ollama\ollama.exe` (`OLLAMA_MODELS=D:\OllamaModels`) |
| **Ollama Pulled Models** | Pending Verification | Not queried/started yet during read-only planning |
| **Cloud API Keys** | Observed | `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY` are all unset in shell |
| **Target RBI Corpus** | Pending Verification | Exact 10–15 official PDFs not yet selected, downloaded, or verified |

---

## 8. Key Risks & Explicit Assumptions

### 8.1 Risks

| ID | Risk | Likelihood / Impact | Mitigation |
| :--- | :--- | :---: | :--- |
| **R-01** | **`C:` drive has 0 MB free** — installs/temp files/caches crash immediately | High / High | Put `.venv`, `TEMP`, `TMP`, `UV_CACHE_DIR`, HuggingFace cache, and data strictly on `D:\`. Keep PyTorch/model footprint lean (`D:` has ~18.9 GB free). |
| **R-02** | **Disk pressure on `D:`** from large CUDA PyTorch wheels or big models | Medium / High | Prefer lightweight CPU `torch` wheel or minimal embeddings (`~100–150 MB` class model) unless GPU acceleration is explicitly needed; avoid downloading multiple large LLM/reranker models. |
| **R-03** | **Scanned / multi-column / table-heavy RBI PDFs** degrade extraction | Medium / High | Select text-selectable PDFs for MVP; detect low-text pages (`char_count < min_chars`), log warnings, and manually spot-check 3+ extracted PDFs. |
| **R-04** | **Stale or superseded RBI circulars** mislead users | Medium / High | Record `status`, `issue_date`, `effective_date`, `supersedes_doc_id` in manifest and display prominently on every citation card; document corpus snapshot date. |
| **R-05** | **Uncalibrated abstention thresholds** cause false abstentions or hallucinations | Medium / Medium | Separate pre-LLM sufficiency gate + LLM abstention sentinel; calibrate thresholds only on real benchmark queries and report confusion counts honestly. |
| **R-06** | **Local Ollama model absent or slow** | Medium / Medium | Inspect `D:\OllamaModels` / `ollama list` in M0 before selecting default LLM; keep `LLMProvider` swappable and `--retrieval-only` eval functional offline. |
| **R-07** | **Prompt injection via document text** | Low / High | Enforce untrusted-data delimiter tags, escape closing tags, explicit system instruction hierarchy, no tool-calling surface, automated injection test. |
| **R-08** | **Single-day time overrun** | Medium / Medium | Build strict P0 vertical slice (M0→M4) before optional cross-encoder reranking (M5); cap corpus at 10–15 PDFs and benchmark at 20–30 verified Q&A items. |

### 8.2 Explicit Assumptions

1. Selected MVP RBI PDFs are text-selectable and publicly accessible for lawful local research use.
2. No paid cloud API key is assumed; local Ollama is available as a candidate backend once installed models are verified in M0.
3. Hardware (`23.69 GB` RAM, 16 logical CPUs, optional RTX 4050 `6 GB` VRAM) comfortably supports small embedding models, exact FAISS `IndexFlatIP`, BM25, and optional small cross-encoder on a 10–15 PDF corpus.
4. Benchmark ground truth will be created and verified manually against actual PDF pages — never synthesized from LLM outputs without human verification.
5. `D:\RegulatoryLens` will be initialized as a Git repository once implementation is approved (optional local init).

---

## 9. Plan Navigation

- [ARCHITECTURE.md](./ARCHITECTURE.md) — Mermaid diagrams, module layout, Pydantic v2 contracts, retrieval/citation/security/error design
- [DECISIONS.md](./DECISIONS.md) — Architectural Decision Records (ADRs) with alternatives and trade-offs
- [DATA_AND_EVALUATION.md](./DATA_AND_EVALUATION.md) — Official RBI source verification, versioning/effective-date rules, manifest schema, reproducible benchmark
- [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) — Single-day prioritized milestones, acceptance criteria, test cases, planned commands
- [AGENTS.md](../AGENTS.md) — Persistent engineering rules for coding agents
